#include <iomanip>
#include <version.h>

#include "dxvk_shader_cache.h"

#include "../util/util_time.h"

namespace dxvk {

  constexpr char ShaderCacheVersion[] = DXVK_VERSION "-partydeck-2";

  DxvkShaderCache::Instance DxvkShaderCache::s_instance;

  DxvkShaderCache::DxvkShaderCache()
  : m_filePaths(getDefaultFilePaths()) {

  }


  DxvkShaderCache::~DxvkShaderCache() {
    if (m_writer.joinable()) {
      { std::unique_lock lock(m_writeMutex);
        m_writeQueue.push(nullptr);
        m_writeCond.notify_one();
      }

      m_writer.join();
    }
  }


  Rc<DxvkIrShader> DxvkShaderCache::lookupShader(
    const std::string&                name,
    const DxvkIrShaderCreateInfo&     options) {
    if (!ensureStatus(Status::OpenReadWrite))
      return nullptr;

    LutKey k = { };
    k.name = name;
    k.createInfo = options;

    std::unique_lock lock(m_fileMutex);
    if (m_status.load() != Status::OpenReadWrite)
      return nullptr;

    auto entry = m_lut.find(k);

    if (entry == m_lut.end()) {
      if (Logger::logLevel() <= LogLevel::Debug)
        Logger::debug(str::format("Shader cache miss: ", name));

      return nullptr;
    }

    if (Logger::logLevel() <= LogLevel::Debug) {
      Logger::debug(str::format("Shader cache hit: ", name,
        " (offset: ", entry->second.offset,
        ", size: ", entry->second.binarySize,
        ", metadata: ", entry->second.metadataSize, ")"));
    }

    Rc<DxvkIrShader> shader;
    try {
      shader = loadCachedShaderLocked(entry->first, entry->second);
    } catch (const std::exception& error) {
      Logger::warn(str::format("Failed to read shader cache: ", error.what()));
    }

    if (!shader) {
      Logger::warn(str::format("Failed to load cached shader ", name));

      m_lut.clear();
      try {
        if (openWriteOnlyLocked()) {
          m_status.store(Status::OpenWriteOnly);
        } else {
          Logger::warn(str::format("Failed to re-initialize shader cache ", name));
          disableLocked();
        }
      } catch (const std::exception& error) {
        Logger::warn(str::format("Failed to reset shader cache: ", error.what()));
        disableLocked();
      }
    }

    return shader;
  }


  void DxvkShaderCache::addShader(Rc<DxvkIrShader> shader) {
    if (!ensureStatus(Status::OpenWriteOnly))
      return;

    LutKey k = { };
    k.name = shader->debugName();
    k.createInfo = shader->getShaderCreateInfo();

    std::unique_lock fileLock(m_fileMutex);
    if (m_status.load() < Status::OpenWriteOnly)
      return;

    if (m_lut.find(k) == m_lut.end()) {
      std::unique_lock lock(m_writeMutex);
      m_writeQueue.push(std::move(shader));
      m_writeCond.notify_one();

      if (!m_writer.joinable())
        m_writer = dxvk::thread([this] { runWriter(); });
    }
  }


  bool DxvkShaderCache::ensureStatus(Status status) {
    auto currentStatus = m_status.load();

    if (currentStatus == Status::Uninitialized)
      currentStatus = initialize();

    return currentStatus >= status;
  }


  DxvkShaderCache::Status DxvkShaderCache::initialize() {
    std::unique_lock lock(m_fileMutex);
    auto status = m_status.load();

    if (status != Status::Uninitialized)
      return status;

    try {
      status = tryInitializeLocked();
    } catch (const std::exception& error) {
      Logger::warn(str::format("Failed to initialize shader cache: ", error.what()));
      status = Status::CacheDisabled;
    }

    if (status == Status::CacheDisabled)
      disableLocked();

    m_status.store(status);
    return status;
  }


  DxvkShaderCache::Status DxvkShaderCache::tryInitializeLocked() {
    if (m_filePaths.directory.empty() || m_filePaths.binFile.empty() || m_filePaths.lutFile.empty()) {
      Logger::warn("No path found for shader cache, consider setting DXVK_SHADER_CACHE_PATH.");
      return Status::CacheDisabled;
    }

    if (openReadWriteLocked()) {
      if (parseLut())
        return Status::OpenReadWrite;
    }

    if (openWriteOnlyLocked())
      return Status::OpenWriteOnly;

    return Status::CacheDisabled;
  }


  bool DxvkShaderCache::openReadWriteLocked() {
    auto path = m_filePaths.directory + env::PlatformDirSlash;

    auto flags = util::FileFlags(
      util::FileFlag::AllowRead,
      util::FileFlag::AllowWrite,
      util::FileFlag::Exclusive);

    m_binFile.open(path + m_filePaths.binFile, flags);
    m_lutFile.open(path + m_filePaths.lutFile, flags);

    if (!m_binFile || !m_lutFile)
      return false;

    Logger::info(str::format("Found cache file: ", path + m_filePaths.binFile));
    return true;
  }


  bool DxvkShaderCache::openWriteOnlyLocked() {
    // A recreated pair must never retain offsets from the discarded files.
    m_lut.clear();
    auto path = m_filePaths.directory + env::PlatformDirSlash;

    auto flags = util::FileFlags(
      util::FileFlag::AllowRead,
      util::FileFlag::AllowWrite,
      util::FileFlag::Truncate,
      util::FileFlag::Exclusive);

    m_binFile.open(path + m_filePaths.binFile, flags);
    m_lutFile.open(path + m_filePaths.lutFile, flags);

    if (!m_binFile || !m_lutFile) {
      if (!env::createDirectory(m_filePaths.directory)) {
        Logger::warn(str::format("Failed to create directory: ", m_filePaths.directory));
        return false;
      }

      m_binFile.open(path + m_filePaths.binFile, flags);
      m_lutFile.open(path + m_filePaths.lutFile, flags);
    }

    if (!m_binFile)
      Logger::warn(str::format("Failed to create ", path + m_filePaths.binFile, ", disabling cache"));

    if (!m_lutFile)
      Logger::warn(str::format("Failed to create ", path + m_filePaths.lutFile, ", disabling cache"));

    if (!m_binFile || !m_lutFile)
      return false;

    Logger::info(str::format("Created cache file: ", path + m_filePaths.binFile));

    LutHeader header = { };
    header.magic = { 'D', 'X', 'V', 'K' };
    header.versionString = ShaderCacheVersion;

    if (!writeHeader(m_lutFile, header)) {
      Logger::warn(str::format("Failed to write cache header: ", path + m_filePaths.lutFile));
      return false;
    }

    return true;
  }


  void DxvkShaderCache::disableLocked() {
    m_lut.clear();
    m_binFile = util::File();
    m_lutFile = util::File();
    m_status.store(Status::CacheDisabled);
  }


  bool DxvkShaderCache::parseLut() {
    LutHeader header;
    Reader reader = { m_lutFile, 0u, m_lutFile.size() };
    if (reader.end > MaxLutSize) {
      Logger::warn("Shader cache look-up table exceeds the cache budget.");
      return false;
    }

    if (!reader.readBytes(header.magic.data(), header.magic.size())
     || header.magic != std::array<char, 4u>{ 'D', 'X', 'V', 'K' }
     || !reader.readString(header.versionString)) {
      Logger::warn("Failed to parse cache file header.");
      return false;
    }

    if (header.versionString != ShaderCacheVersion) {
      Logger::warn(str::format("Cache was created with version ", header.versionString,
        ", but current version is ", ShaderCacheVersion, ". Discarding old cache."));
      return false;
    }

    decltype(m_lut) lut;
    size_t cacheSize = m_binFile.size();

    while (reader.remaining()) {
      LutKey k;
      LutEntry e;

      if (!readShaderLutEntry(reader, k, e)
       || !e.binarySize || !e.metadataSize
       || uint64_t(e.binarySize) + e.metadataSize > MaxRecordSize
       || e.offset > cacheSize
       || e.binarySize > cacheSize - e.offset
       || e.metadataSize > cacheSize - e.offset - e.binarySize) {
        Logger::warn("Failed to parse cache look-up table.");
        return false;
      }

      lut.insert_or_assign(std::move(k), e);
    }

    m_lut = std::move(lut);

    std::stringstream message;
    message << "Cache: " << m_lut.size() << " shaders (";

    if (cacheSize >= (1ull << 20)) {
      auto mib = (10ull * cacheSize) >> 20;
      message << (mib / 10ull) << "." << (mib % 10ull) << " MB";
    } else {
      message << (cacheSize >> 10u) << " kB";
    }

    message << ")";

    Logger::info(message.str());
    return true;
  }

  bool DxvkShaderCache::writeShaderXfbInfo(util::File& stream, const dxbc_spv::ir::IoXfbInfo& xfb) {
    return writeString(stream, xfb.semanticName)
        && write(stream, xfb.semanticIndex)
        && write(stream, xfb.componentMask)
        && write(stream, xfb.stream)
        && write(stream, xfb.buffer)
        && write(stream, xfb.offset)
        && write(stream, xfb.stride);
  }


  bool DxvkShaderCache::writeShaderCreateInfo(util::File& stream, const DxvkIrShaderCreateInfo& createInfo) {
    bool status = write(stream, createInfo.options)
               && write(stream, createInfo.flatShadingInputs)
               && write(stream, createInfo.rasterizedStream);

    status = status && write(stream, uint32_t(createInfo.xfbEntries.size()));

    for (const auto& xfb : createInfo.xfbEntries)
      status = status && writeShaderXfbInfo(stream, xfb);

    return status;
  }


  Rc<DxvkIrShader> DxvkShaderCache::loadCachedShaderLocked(const LutKey& key, const LutEntry& entry) {
    size_t size = m_binFile.size();
    if (!entry.binarySize || !entry.metadataSize
     || uint64_t(entry.binarySize) + entry.metadataSize > MaxRecordSize
     || entry.offset > size
     || entry.binarySize > size - entry.offset
     || entry.metadataSize > size - entry.offset - entry.binarySize)
      return nullptr;

    std::vector<uint8_t> ir(entry.binarySize);
    Reader binary = { m_binFile, size_t(entry.offset), size_t(entry.offset) + entry.binarySize };

    if (!binary.readBytes(ir.data(), ir.size())) {
      Logger::warn("Failed to read cached shader binary");
      return nullptr;
    }

    std::vector<uint8_t> metadataBytes(entry.metadataSize);
    Reader reader = { m_binFile, binary.end, binary.end + entry.metadataSize };
    if (!reader.readBytes(metadataBytes.data(), metadataBytes.size()))
      return nullptr;

    uint64_t checksum = bit::fnv1a_iter(
      bit::fnv1a_hash(ir.data(), ir.size()),
      bit::fnv1a_hash(metadataBytes.data(), metadataBytes.size()));
    if (entry.checksum != checksum) {
      Logger::warn("Checksum mismatch for cached shader or metadata");
      return nullptr;
    }

    reader.offset = binary.end;
    DxvkShaderMetadata metadata;
    if (!readShaderMetadata(reader, metadata)) {
      Logger::warn("Failed to read cached shader metadata");
      return nullptr;
    }

    DxvkPipelineLayoutBuilder layout;
    if (!readShaderLayout(reader, layout) || reader.remaining()) {
      Logger::warn("Failed to read cached shader binding layout");
      return nullptr;
    }

    return new DxvkIrShader(key.name, key.createInfo, std::move(metadata), std::move(layout), std::move(ir));
  }

  bool DxvkShaderCache::writeShaderLutEntry(DxvkIrShader& shader, const LutEntry& entry) {
    return writeString(m_lutFile, shader.debugName())
        && writeShaderCreateInfo(m_lutFile, shader.getShaderCreateInfo())
        && write(m_lutFile, entry)
        && m_lutFile.size() <= MaxLutSize;
  }


  bool DxvkShaderCache::writeShaderToCache(DxvkIrShader& shader) {
    auto entry = writeShaderBinary(m_binFile, shader);

    if (!entry)
      return false;

    return writeShaderLutEntry(shader, *entry);
  }


  bool DxvkShaderCache::readShaderIo(Reader& reader, DxvkShaderIo& io) {
    uint8_t varCount = 0u;

    if (!reader.read(varCount) || varCount > reader.remaining() / 14u)
      return false;

    for (uint32_t i = 0u; i < varCount; i++) {
      DxvkShaderIoVar var = { };

      if (!reader.read(var.builtIn)
       || !reader.read(var.location)
       || !reader.read(var.componentIndex)
       || !reader.read(var.componentCount)
       || !reader.read(var.isPatchConstant)
       || !reader.read(var.semanticIndex)
       || !reader.readString(var.semanticName))
        return false;

      io.add(std::move(var));
    }

    return true;
  }


  bool DxvkShaderCache::readShaderMetadata(Reader& reader, DxvkShaderMetadata& metadata) {
    bool status = reader.read(metadata.stage)
               && reader.read(metadata.flags)
               && reader.read(metadata.specConstantMask)
               && readShaderIo(reader, metadata.inputs)
               && readShaderIo(reader, metadata.outputs)
               && reader.read(metadata.inputTopology)
               && reader.read(metadata.outputTopology)
               && reader.read(metadata.flatShadingInputs)
               && reader.read(metadata.rasterizedStream)
               && reader.read(metadata.patchVertexCount);

    for (auto& xfb : metadata.xfbStrides)
      status = status && reader.read(xfb);

    return status;
  }


  bool DxvkShaderCache::readShaderLayout(Reader& reader, DxvkPipelineLayoutBuilder& layout) {
    VkShaderStageFlags stageMask = { };

    if (!reader.read(stageMask))
      return false;

    layout = DxvkPipelineLayoutBuilder(stageMask);

    // Read push data blocks
    uint32_t pushDataMask = 0u;

    if (!reader.read(pushDataMask))
      return false;

    for (uint32_t i = 0u; i < bit::popcnt(pushDataMask); i++) {
      DxvkPushDataBlock block = { };

      if (!reader.read(block))
        return false;

      layout.addPushData(block);
    }

    // Read shader binding info
    uint32_t bindingCount = 0u;

    if (!reader.read(bindingCount) || bindingCount > reader.remaining() / sizeof(DxvkShaderDescriptor))
      return false;

    for (uint32_t i = 0u; i < bindingCount; i++) {
      DxvkShaderDescriptor binding = { };

      if (!reader.read(binding))
        return false;

      layout.addBindings(1u, &binding);
    }

    // Read sampler heap mappings
    uint32_t samplerHeapCount = 0u;

    if (!reader.read(samplerHeapCount) || samplerHeapCount > reader.remaining() / sizeof(DxvkShaderBinding))
      return false;

    for (uint32_t i = 0u; i < samplerHeapCount; i++) {
      DxvkShaderBinding binding = { };

      if (!reader.read(binding))
        return false;

      layout.addSamplerHeap(binding);
    }

    // Read spec data mappings
    uint32_t specDataCount = 0u;

    if (!reader.read(specDataCount) || specDataCount > reader.remaining() / sizeof(DxvkShaderBinding))
      return false;

    for (uint32_t i = 0u; i < specDataCount; i++) {
      DxvkShaderBinding binding = { };

      if (!reader.read(binding))
        return false;

      layout.addSpecDataBuffer(binding);
    }

    return true;
  }


  bool DxvkShaderCache::readShaderXfbInfo(Reader& reader, dxbc_spv::ir::IoXfbInfo& xfb) {
    return reader.readString(xfb.semanticName)
        && reader.read(xfb.semanticIndex)
        && reader.read(xfb.componentMask)
        && reader.read(xfb.stream)
        && reader.read(xfb.buffer)
        && reader.read(xfb.offset)
        && reader.read(xfb.stride);
 }


  bool DxvkShaderCache::readShaderLutKey(Reader& reader, LutKey& key) {
    bool status = reader.readString(key.name)
               && reader.read(key.createInfo.options)
               && reader.read(key.createInfo.flatShadingInputs)
               && reader.read(key.createInfo.rasterizedStream);

    uint32_t xfbCount = 0u;
    status = status && reader.read(xfbCount);

    // Each stream-output entry needs a string length and eight scalar bytes.
    if (!status || reader.remaining() < sizeof(LutEntry)
     || xfbCount > (reader.remaining() - sizeof(LutEntry)) / 10u)
      return false;

    for (uint32_t i = 0u; i < xfbCount; i++) {
      dxbc_spv::ir::IoXfbInfo xfb;
      if (!readShaderXfbInfo(reader, xfb))
        return false;
      key.createInfo.xfbEntries.push_back(std::move(xfb));
    }

    return status;
  }


  bool DxvkShaderCache::readShaderLutEntry(Reader& reader, LutKey& key, LutEntry& entry) {
    return readShaderLutKey(reader, key) && reader.read(entry);
  }


  void DxvkShaderCache::runWriter() {
    small_vector<Rc<DxvkIrShader>, 32u> localQueue;

    env::setThreadName("dxvk-cache");

    bool stop = false;

    while (!stop) {
      std::unique_lock lock(m_writeMutex);

      m_writeCond.wait(lock, [this] {
        return !m_writeQueue.empty();
      });

      auto entry = std::move(m_writeQueue.front());
      m_writeQueue.pop();

      lock.unlock();

      stop = !entry;
      bool drain = stop;

      if (entry) {
        localQueue.push_back(std::move(entry));
        drain = localQueue.size() == localQueue.capacity();
      }

      if (drain) {
        std::unique_lock fileLock(m_fileMutex);

        if (m_status.load() < Status::OpenWriteOnly)
          return;

        try {
          for (const auto& shader : localQueue) {
            if (!writeShaderToCache(*shader)) {
              Logger::warn("Failed to write cache file; disabling shader cache.");
              disableLocked();
              return;
            }
          }

          if (!m_binFile.flush() || !m_lutFile.flush()) {
            Logger::warn("Failed to flush cache file; disabling shader cache.");
            disableLocked();
            return;
          }
        } catch (const std::exception& error) {
          Logger::warn(str::format("Failed to write shader cache: ", error.what()));
          disableLocked();
          return;
        }

        localQueue.clear();
      }
    }
  }


  bool DxvkShaderCache::writeShaderLayout(util::File& stream, const DxvkPipelineLayoutBuilder& layout) {
    bool status = write(stream, layout.getStageMask())
               && write(stream, layout.getPushDataMask());

    for (auto pushIndex : bit::BitMask(layout.getPushDataMask()))
      status = status && write(stream, layout.getPushDataBlock(pushIndex));

    auto bindings = layout.getBindings();
    status = status && write(stream, uint32_t(bindings.bindingCount));

    for (size_t i = 0u; i < bindings.bindingCount; i++)
      status = status && write(stream, bindings.bindings[i]);

    status = status && write(stream, uint32_t(layout.getSamplerHeapBindingCount()));

    for (size_t i = 0u; i < layout.getSamplerHeapBindingCount(); i++)
      status = status && write(stream, layout.getSamplerHeapBinding(i));

    status = status && write(stream, uint32_t(layout.getSpecDataBindingCount()));

    for (size_t i = 0u; i < layout.getSpecDataBindingCount(); i++)
      status = status && write(stream, layout.getSpecDataBinding(i));

    return status;
  }


  bool DxvkShaderCache::writeShaderIo(util::File& stream, const DxvkShaderIo& io) {
    bool status = write(stream, uint8_t(io.getVarCount()));

    for (uint32_t i = 0u; i < io.getVarCount(); i++) {
      const auto& var = io.getVar(i);

      status = status && write(stream, var.builtIn)
                      && write(stream, var.location)
                      && write(stream, var.componentIndex)
                      && write(stream, var.componentCount)
                      && write(stream, var.isPatchConstant)
                      && write(stream, var.semanticIndex)
                      && writeString(stream, var.semanticName);
    }

    return status;
  }


  bool DxvkShaderCache::writeShaderMetadata(util::File& stream, const DxvkShaderMetadata& metadata) {
    bool status = write(stream, metadata.stage)
               && write(stream, metadata.flags)
               && write(stream, metadata.specConstantMask)
               && writeShaderIo(stream, metadata.inputs)
               && writeShaderIo(stream, metadata.outputs)
               && write(stream, metadata.inputTopology)
               && write(stream, metadata.outputTopology)
               && write(stream, metadata.flatShadingInputs)
               && write(stream, metadata.rasterizedStream)
               && write(stream, metadata.patchVertexCount);

    for (const auto& xfb : metadata.xfbStrides)
      status = status && write(stream, xfb);

    return status;
  }


  std::optional<DxvkShaderCache::LutEntry> DxvkShaderCache::writeShaderBinary(util::File& stream, DxvkIrShader& shader) {
    auto [data, size] = shader.getSerializedIr();
    if (size > MaxRecordSize)
      return std::nullopt;

    LutEntry entry = { };
    entry.offset = stream.size();
    entry.binarySize = size;

    if (!writeBytes(stream, data, size)
     || !writeShaderMetadata(stream, shader.getShaderMetadata())
     || !writeShaderLayout(stream, shader.getLayout()))
      return std::nullopt;


    entry.metadataSize = uint32_t(uint64_t(stream.size()) - (entry.offset + entry.binarySize));
    if (entry.metadataSize > MaxRecordSize - entry.binarySize)
      return std::nullopt;
    std::vector<uint8_t> metadata(entry.metadataSize);
    if (!stream.read(entry.offset + entry.binarySize, metadata.size(), metadata.data()))
      return std::nullopt;

    entry.checksum = bit::fnv1a_iter(
      bit::fnv1a_hash(data, size), bit::fnv1a_hash(metadata.data(), metadata.size()));
    return std::make_optional(entry);
  }


  bool DxvkShaderCache::writeHeader(util::File& stream, const LutHeader& header) {
    return writeBytes(stream, header.magic.data(), header.magic.size())
        && writeString(stream, header.versionString);
  }


  DxvkShaderCache::FilePaths DxvkShaderCache::getDefaultFilePaths() {
    std::string cachePath = env::getEnvVar("DXVK_SHADER_CACHE_PATH");

    if (cachePath.empty()) {
      #ifdef _WIN32
      cachePath = env::getEnvVar("LOCALAPPDATA");
      #endif

      if (cachePath.empty())
        cachePath = env::getEnvVar("XDG_CACHE_HOME");

      if (cachePath.empty()) {
        cachePath = env::getEnvVar("HOME");

        if (!cachePath.empty()) {
          cachePath += env::PlatformDirSlash;
          cachePath += ".cache";
        }
      }

      if (!cachePath.empty()) {
        cachePath += env::PlatformDirSlash;
        cachePath += "dxvk";
      }
    }

    if (cachePath.empty())
      return FilePaths();

    // Determine file name based on the actual executable,
    // including the containing directory.
    std::string exePath = env::getExePath();

    if (exePath.empty())
      return FilePaths();

    size_t pathStart = exePath.find_last_of(env::PlatformDirSlash);

    if (pathStart != std::string::npos)
      pathStart = exePath.find_last_of(env::PlatformDirSlash, pathStart);

    if (pathStart == std::string::npos)
      pathStart = 0u;

    uint64_t hash = bit::fnv1a_init();

    for (size_t i = pathStart; i < exePath.size(); i++)
      hash = bit::fnv1a_iter(hash, uint8_t(exePath[i]));

    std::string baseName = str::format(std::hex, std::setw(16u), std::setfill('0'), hash);

    FilePaths paths;
    paths.directory = cachePath;
    paths.lutFile = baseName + ".dxvk.lut";
    paths.binFile = baseName + ".dxvk.bin";
    return paths;
  }


  Rc<DxvkShaderCache> DxvkShaderCache::getInstance() {
    std::unique_lock lock(s_instance.mutex);

    while (s_instance.instance) {
      auto useCount = s_instance.instance->m_useCount.load();

      while (useCount) {
        // Try to acquire reference from a non-zero ref count to
        // ensure the object doesn't get destroyed in the meantime
        if (s_instance.instance->m_useCount.compare_exchange_strong(useCount, useCount + 1u))
          return Rc<DxvkShaderCache>::unsafeCreate(s_instance.instance);
      }

      // If the ref count is zero, don't try to revive the object to avoid
      // weird data races. Instead, wait for the object to get torn down
      // and potentially recreated by another thread.
      // Can't compare the pointers directly since a new cache might get
      // the exact same pointer.
      s_instance.cond.wait(lock, [&, cVersion = s_instance.version] {
        return s_instance.version != cVersion;
      });
    }

    s_instance.instance = new DxvkShaderCache();
    s_instance.version += 1u;
    s_instance.cond.notify_one();
    return s_instance.instance;
  }


  void DxvkShaderCache::freeInstance() {
    std::lock_guard lock(s_instance.mutex);

    if (s_instance.instance == this) {
      s_instance.instance = nullptr;
      s_instance.version += 1u;
      s_instance.cond.notify_one();
    }

    // Keep lock, we want to ensure all files are unlocked before
    // any other thread can recreate the shader cache.
    delete this;
  }


  size_t DxvkShaderCache::LutKey::hash() const {
    DxvkHashState hash;
    hash.add(bit::fnv1a_hash(name.data(), name.size()));
    hash.add(createInfo.hash());
    return hash;
  }


  bool DxvkShaderCache::LutKey::eq(const LutKey& k) const {
    return name == k.name && createInfo.eq(k.createInfo);
  }

}
