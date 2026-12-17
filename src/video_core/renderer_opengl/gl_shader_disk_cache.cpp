// Copyright 2020-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Copyright 2019 yuzu Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <cstring>
#if defined(__linux__) && !defined(HAVE_LIBRETRO_VFS)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#include "common/thread_worker.h"
#endif
#include <fmt/format.h>

#include "common/common_paths.h"
#include "common/common_types.h"
#include "common/file_util.h"
#include "common/logging/log.h"
#include "common/scm_rev.h"
#include "common/settings.h"
#include "common/zstd_compression.h"
#include "video_core/renderer_opengl/gl_shader_disk_cache.h"
#include "video_core/pica/shader_setup.h"

namespace OpenGL {

constexpr std::size_t HASH_LENGTH = 64;
using ShaderCacheVersionHash = std::array<u8, HASH_LENGTH>;

enum class TransferableEntryKind : u32 {
    Raw,
};

enum class PrecompiledEntryKind : u32 {
    Decompiled,
    Dump,
};

constexpr u32 NativeVersion = 1;

// The hash is based on relevant files. The list of files can be found at src/common/CMakeLists.txt
// and CMakeModules/GenerateSCMRev.cmake
ShaderCacheVersionHash GetShaderCacheVersionHash() {
    ShaderCacheVersionHash hash{};
    const std::size_t length = std::min(std::strlen(Common::g_shader_cache_version), hash.size());
    std::memcpy(hash.data(), Common::g_shader_cache_version, length);
    return hash;
}

// A process can stop part way through appending a record. Keep all completed
// entries and never append behind an unreadable tail.
static bool TrimTail(FileUtil::IOFile& file, u64 offset) {
    file.Clear();
    if (file.Resize(offset) && file.Seek(offset, SEEK_SET)) {
        LOG_WARNING(Render_OpenGL, "Recovered shader cache prefix of {} bytes", offset);
        return true;
    }
    file.Close();
    LOG_ERROR(Render_OpenGL, "Could not repair shader cache tail at {} bytes", offset);
    return false;
}

ShaderDiskCacheRaw::ShaderDiskCacheRaw(u64 unique_identifier, ProgramType program_type,
                                       RawShaderConfig config, ProgramCode program_code)
    : unique_identifier{unique_identifier}, program_type{program_type}, config{config},
      program_code{std::move(program_code)} {}

bool ShaderDiskCacheRaw::Load(FileUtil::IOFile& file) {
    if (file.ReadBytes(&unique_identifier, sizeof(u64)) != sizeof(u64) ||
        file.ReadBytes(&program_type, sizeof(u32)) != sizeof(u32)) {
        return false;
    }

    u64 reg_array_len{};
    if (file.ReadBytes(&reg_array_len, sizeof(u64)) != sizeof(u64)) {
        return false;
    }

    if (reg_array_len > config.reg_array.size() ||
        file.ReadArray(config.reg_array.data(), reg_array_len) != reg_array_len) {
        return false;
    }

    // Read in type specific configuration
    if (program_type == ProgramType::VS) {
        u64 code_len{};
        if (file.ReadBytes(&code_len, sizeof(u64)) != sizeof(u64)) {
            return false;
        }
        if (code_len != Pica::MAX_PROGRAM_CODE_LENGTH + Pica::MAX_SWIZZLE_DATA_LENGTH) {
            return false;
        }
        program_code.resize(code_len);
        if (file.ReadArray(program_code.data(), code_len) != code_len) {
            return false;
        }
    }

    return true;
}

bool ShaderDiskCacheRaw::Save(FileUtil::IOFile& file) const {
    if (file.WriteObject(unique_identifier) != 1 ||
        file.WriteObject(static_cast<u32>(program_type)) != 1) {
        return false;
    }

    // Just for future proofing, save the sizes of the array to the file
    const std::size_t reg_array_len = Pica::RegsInternal::NUM_REGS;
    if (file.WriteObject(static_cast<u64>(reg_array_len)) != 1) {
        return false;
    }
    if (file.WriteArray(config.reg_array.data(), reg_array_len) != reg_array_len) {
        return false;
    }

    if (program_type == ProgramType::VS) {
        const std::size_t code_len = program_code.size();
        if (file.WriteObject(static_cast<u64>(code_len)) != 1) {
            return false;
        }
        if (file.WriteArray(program_code.data(), code_len) != code_len) {
            return false;
        }
    }
    return true;
}

// Flush hands every complete record to the OS before the draw returns. On native
// Linux also request a media sync; a slow SD card must not stall the GL thread.
struct ShaderDiskCache::ProgramSync {
#if defined(__linux__) && !defined(HAVE_LIBRETRO_VFS)
    Common::ThreadWorker worker{1, "GL cache sync"};
    std::atomic_bool queued{};

    ~ProgramSync() {
        worker.WaitForRequests();
    }

    void Request(int fd) {
        if (queued.exchange(true)) {
            return;
        }
        const int copy = dup(fd);
        if (copy < 0) {
            queued = false;
            LOG_ERROR(Render_OpenGL, "Could not schedule shader cache sync");
            return;
        }
        worker.QueueWork([this, copy] {
            // A write racing this sync must be able to request the next one.
            queued = false;
            if (fdatasync(copy) != 0) {
                LOG_ERROR(Render_OpenGL, "Could not sync shader cache");
            }
            close(copy);
        });
    }
#endif
};

ShaderDiskCache::~ShaderDiskCache() {
#if defined(__linux__) && !defined(HAVE_LIBRETRO_VFS)
    program_sync.reset();
    if (precompiled_file.IsOpen()) {
        precompiled_file.Close();
    }
    if (directory_lock >= 0) {
        close(directory_lock);
    }
#endif
}

ShaderDiskCache::ShaderDiskCache(u64 program_id, bool separable, const std::string& file_suffix)
    : separable{separable}, program_id{program_id},
      title_id{file_suffix.empty() ? std::string{}
                                   : fmt::format("{:016X}{}", program_id, file_suffix)},
      transferable_file(AppendTransferableFile()),
      // seperable shaders use the virtual precompile file, that already has a header.
      precompiled_file(AppendPrecompiledFile(!separable)) {}

std::optional<std::vector<ShaderDiskCacheRaw>> ShaderDiskCache::LoadTransferable() {
    const bool has_title_id = GetProgramID() != 0;
    if (!Settings::values.use_hw_shader || !Settings::values.use_disk_shader_cache ||
        !has_title_id) {
        return std::nullopt;
    }
    tried_to_load = true;

    if (!transferable_file.IsOpen() || transferable_file.GetSize() == 0) {
        LOG_INFO(Render_OpenGL, "No transferable shader cache found for game with title id={}",
                 GetTitleID());
        return std::nullopt;
    }

    u32 version{};
    if (!transferable_file.Seek(0, SEEK_SET)) {
        return std::nullopt;
    }
    if (transferable_file.ReadBytes(&version, sizeof(version)) != sizeof(version)) {
        LOG_ERROR(Render_OpenGL,
                  "Failed to get transferable cache version for title id={} - removing",
                  GetTitleID());
        if (separable) {
            InvalidateAll();
        } else if (TrimTail(transferable_file, 0)) {
            transferable_file.WriteObject(NativeVersion);
            transferable_file.Flush();
        }
        return std::nullopt;
    }

    if (version < NativeVersion) {
        LOG_INFO(Render_OpenGL, "Transferable shader cache is old - removing");
        InvalidateAll();
        return std::nullopt;
    }
    if (version > NativeVersion) {
        LOG_WARNING(Render_OpenGL, "Transferable shader cache was generated with a newer version "
                                   "of the emulator - skipping");
        transferable_file.Close();
        return std::nullopt;
    }

    // Version is valid, load the shaders
    std::vector<ShaderDiskCacheRaw> raws;
    const u64 end = transferable_file.GetSize();
    while (transferable_file.Tell() < end) {
        const u64 start = transferable_file.Tell();
        TransferableEntryKind kind{};
        ShaderDiskCacheRaw entry;
        if (transferable_file.ReadBytes(&kind, sizeof(kind)) != sizeof(kind) || kind != TransferableEntryKind::Raw ||
            !entry.Load(transferable_file)) {
            TrimTail(transferable_file, start);
            break;
        }
        transferable.insert(entry.GetUniqueIdentifier());
        raws.push_back(std::move(entry));
    }

    LOG_INFO(Render_OpenGL, "Found a transferable disk cache with {} entries", raws.size());
    return {std::move(raws)};
}

std::pair<std::unordered_map<u64, ShaderDiskCacheDecompiled>, ShaderDumpsMap>
ShaderDiskCache::LoadPrecompiled(bool compressed) {
    if (!IsUsable())
        return {};

    if (precompiled_file.GetSize() == 0) {
        LOG_INFO(Render_OpenGL, "No precompiled shader cache found for game with title id={}",
                 GetTitleID());
        return {};
    }

    auto result = LoadPrecompiledFile(precompiled_file, compressed);
    if (!result) {
        LOG_INFO(Render_OpenGL,
                 "Failed to load precompiled cache for game with title id={} - removing",
                 GetTitleID());
        InvalidatePrecompiled();
        return {};
    }
    return std::move(*result);
}

std::optional<std::pair<std::unordered_map<u64, ShaderDiskCacheDecompiled>, ShaderDumpsMap>>
ShaderDiskCache::LoadPrecompiledFile(FileUtil::IOFile& file, bool compressed) {
    // Read compressed file from disk and decompress to virtual precompiled cache file
    std::vector<u8> bytes(file.GetSize());
    if (!file.Seek(0, SEEK_SET) ||
        file.ReadBytes(bytes.data(), bytes.size()) != bytes.size()) {
        LOG_ERROR(Render_OpenGL, "Could not read shader cache; preserving file");
        file.Close();
        return std::pair{std::unordered_map<u64, ShaderDiskCacheDecompiled>{}, ShaderDumpsMap{}};
    }
    if (compressed) {
        const std::vector<u8> decompressed =
            Common::Compression::DecompressDataZSTD(bytes);
        if (decompressed.empty()) {
            LOG_ERROR(Render_OpenGL, "Could not decompress precompiled shader cache.");
            return std::nullopt;
        }
        SaveArrayToPrecompiled(decompressed.data(), decompressed.size());
    } else {
        decompressed_precompiled_cache = std::move(bytes);
    }

    decompressed_precompiled_cache_offset = 0;

    ShaderCacheVersionHash file_hash{};
    if (!LoadArrayFromPrecompiled(file_hash.data(), file_hash.size())) {
        return std::nullopt;
    }
    if (GetShaderCacheVersionHash() != file_hash) {
        LOG_INFO(Render_OpenGL, "Precompiled cache is from another version of the emulator");
        return std::nullopt;
    }

    std::unordered_map<u64, ShaderDiskCacheDecompiled> decompiled;
    ShaderDumpsMap dumps;
    std::optional<u64> last_metadata;
    bool metadata_first = false;
    std::optional<std::tuple<std::size_t, u64, ShaderDiskCacheDump>> pending_dump;
    const auto read_entry = [&]() {
        const auto start = decompressed_precompiled_cache_offset;
        PrecompiledEntryKind kind{};
        if (!LoadObjectFromPrecompiled(kind)) {
            return false;
        }

        switch (kind) {
        case PrecompiledEntryKind::Decompiled: {
            u64 unique_identifier{};
            if (!LoadObjectFromPrecompiled(unique_identifier)) {
                return false;
            }

            auto entry = LoadDecompiledEntry();
            if (!entry) {
                return false;
            }
            // (The last one written for an identifier is the one that holds)
            if (start == HASH_LENGTH) {
                metadata_first = true;
            }
            last_metadata = unique_identifier;
            pending_dump.reset();
            decompiled.insert_or_assign(unique_identifier, std::move(*entry));
            break;
        }
        case PrecompiledEntryKind::Dump: {
            u64 unique_identifier;
            if (!LoadObjectFromPrecompiled(unique_identifier)) {
                return false;
            }

            ShaderDiskCacheDump dump;
            if (!LoadObjectFromPrecompiled(dump.binary_format)) {
                return false;
            }

            u32 binary_length{};
            if (!LoadObjectFromPrecompiled(binary_length)) {
                return false;
            }

            if (binary_length >
                decompressed_precompiled_cache.size() - decompressed_precompiled_cache_offset) {
                return false;
            }
            dump.binary.resize(binary_length);
            if (!LoadArrayFromPrecompiled(dump.binary.data(), dump.binary.size())) {
                return false;
            }

            // The last one written: a binary the driver refused is made anew and added at the
            // end of the file (SaveDumpBinaryToFile), and with the first one kept the same
            // binaries were refused and made anew in every run
            // Conventional writers append dump then metadata. Retain the preceding
            // value until we know this append is complete. Older files may also
            // contain records in metadata/dump order.
            pending_dump.reset();
            if (!compressed && !(metadata_first && last_metadata == unique_identifier)) {
                pending_dump.emplace(start, unique_identifier, ShaderDiskCacheDump{});
                if (auto old = dumps.find(unique_identifier); old != dumps.end()) {
                    std::get<2>(*pending_dump) = std::move(old->second);
                }
            }
            last_metadata.reset();
            dumps.insert_or_assign(unique_identifier, std::move(dump));
            break;
        }
        default:
            return false;
        }
        return true;
    };
    auto valid_end = decompressed_precompiled_cache_offset;
    while (decompressed_precompiled_cache_offset < decompressed_precompiled_cache.size()) {
        if (!read_entry()) {
            if (compressed) {
                return std::nullopt;
            }
            break;
        }
        valid_end = decompressed_precompiled_cache_offset;
    }
    if (pending_dump) {
        auto& [start, id, previous] = *pending_dump;
        valid_end = start;
        if (previous.binary.empty()) {
            dumps.erase(id);
        } else {
            dumps.insert_or_assign(id, std::move(previous));
        }
    }
    if (!compressed && valid_end < decompressed_precompiled_cache.size()) {
        TrimTail(file, valid_end);
    }

    LOG_INFO(Render_OpenGL,
             "Found a precompiled disk cache with {} decompiled entries and {} binary entries",
             decompiled.size(), dumps.size());
    if (!compressed) {
        // Only the file of separable shaders is written from this copy of it
        std::vector<u8>{}.swap(decompressed_precompiled_cache);
        decompressed_precompiled_cache_offset = 0;
    }
    return {{std::move(decompiled), std::move(dumps)}};
}

std::optional<ShaderDiskCacheDecompiled> ShaderDiskCache::LoadDecompiledEntry() {

    u8 sanitize_mul;
    if (!LoadObjectFromPrecompiled(sanitize_mul) || sanitize_mul > 1) {
        return std::nullopt;
    }

    u32 code_size{};
    if (!LoadObjectFromPrecompiled(code_size) ||
        code_size > decompressed_precompiled_cache.size() - decompressed_precompiled_cache_offset) {
        return std::nullopt;
    }

    std::string code(code_size, '\0');
    if (!LoadArrayFromPrecompiled(code.data(), code.size())) {
        return std::nullopt;
    }

    ShaderDiskCacheDecompiled entry;
    entry.code = std::move(code);
    entry.sanitize_mul = sanitize_mul;

    return entry;
}

void ShaderDiskCache::SaveDecompiledToFile(FileUtil::IOFile& file, u64 unique_identifier,
                                           const std::string& code, bool sanitize_mul) {
    if (!IsUsable())
        return;

    if (file.WriteObject(static_cast<u32>(PrecompiledEntryKind::Decompiled)) != 1 ||
        file.WriteObject(unique_identifier) != 1 || file.WriteObject(sanitize_mul) != 1 ||
        file.WriteObject(static_cast<u32>(code.size())) != 1 ||
        file.WriteArray(code.data(), code.size()) != code.size()) {
        LOG_ERROR(Render_OpenGL, "Failed to save decompiled cache entry - removing");
        file.Close();
        InvalidatePrecompiled();
    }
}

bool ShaderDiskCache::SaveDecompiledToCache(u64 unique_identifier, const std::string& code,
                                            bool sanitize_mul) {
    if (!SaveObjectToPrecompiled(static_cast<u32>(PrecompiledEntryKind::Decompiled)) ||
        !SaveObjectToPrecompiled(unique_identifier) || !SaveObjectToPrecompiled(sanitize_mul) ||
        !SaveObjectToPrecompiled(static_cast<u32>(code.size())) ||
        !SaveArrayToPrecompiled(code.data(), code.size())) {
        return false;
    }

    return true;
}

void ShaderDiskCache::InvalidateAll() {
    transferable_file.Close();
    if (!FileUtil::Delete(GetTransferablePath())) {
        LOG_ERROR(Render_OpenGL, "Failed to invalidate transferable file={}",
                  GetTransferablePath());
    }
    transferable_file = AppendTransferableFile();

    InvalidatePrecompiled();
}

void ShaderDiskCache::InvalidatePrecompiled() {
    // Clear virtual precompiled cache file
    decompressed_precompiled_cache.resize(0);

    precompiled_file.Close();
    if (!FileUtil::Delete(GetPrecompiledPath())) {
        LOG_ERROR(Render_OpenGL, "Failed to invalidate precompiled file={}", GetPrecompiledPath());
    }
    precompiled_file = AppendPrecompiledFile(!separable);
}

void ShaderDiskCache::SaveRaw(const ShaderDiskCacheRaw& entry) {
    if (!IsUsable())
        return;

    const u64 id = entry.GetUniqueIdentifier();
    if (transferable.find(id) != transferable.end()) {
        // The shader already exists
        return;
    }

    if (!transferable_file.IsOpen()) {
        return;
    }
    const u64 start = transferable_file.GetSize();
    if (!transferable_file.Seek(0, SEEK_END) ||
        transferable_file.WriteObject(TransferableEntryKind::Raw) != 1 ||
        !entry.Save(transferable_file) || !transferable_file.Flush()) {
        LOG_ERROR(Render_OpenGL, "Failed to append raw transferable cache entry");
        TrimTail(transferable_file, start);
        return;
    }
    transferable.insert(id);
}

void ShaderDiskCache::SaveDecompiled(u64 unique_identifier, const std::string& code,
                                     bool sanitize_mul) {
    if (!IsUsable())
        return;

    if (decompressed_precompiled_cache.empty()) {
        SavePrecompiledHeaderToVirtualPrecompiledCache();
    }

    if (!SaveDecompiledToCache(unique_identifier, code, sanitize_mul)) {
        LOG_ERROR(Render_OpenGL,
                  "Failed to save decompiled entry to the precompiled file - removing");
        InvalidatePrecompiled();
    }
}

void ShaderDiskCache::SaveDump(u64 unique_identifier, GLuint program) {
    if (!IsUsable())
        return;

    GLint binary_length{};
    glGetProgramiv(program, GL_PROGRAM_BINARY_LENGTH, &binary_length);

    GLenum binary_format{};
    std::vector<u8> binary(binary_length);
    glGetProgramBinary(program, binary_length, nullptr, &binary_format, binary.data());

    if (!SaveObjectToPrecompiled(static_cast<u32>(PrecompiledEntryKind::Dump)) ||
        !SaveObjectToPrecompiled(unique_identifier) ||
        !SaveObjectToPrecompiled(static_cast<u32>(binary_format)) ||
        !SaveObjectToPrecompiled(static_cast<u32>(binary_length)) ||
        !SaveArrayToPrecompiled(binary.data(), binary.size())) {
        LOG_ERROR(Render_OpenGL, "Failed to save binary program file in shader={:016x} - removing",
                  unique_identifier);
        InvalidatePrecompiled();
        return;
    }
}

void ShaderDiskCache::SaveDumpToFile(u64 unique_identifier, GLuint program, bool sanitize_mul) {
    if (!IsUsable())
        return;

    GLint binary_length{};
    glGetProgramiv(program, GL_PROGRAM_BINARY_LENGTH, &binary_length);

    GLenum binary_format{};
    std::vector<u8> binary(binary_length);
    glGetProgramBinary(program, binary_length, nullptr, &binary_format, binary.data());
    SaveDumpBinaryToFile(unique_identifier, binary_format, binary, sanitize_mul);
}

void ShaderDiskCache::SaveDumpBinaryToFile(u64 unique_identifier, GLenum binary_format,
                                           std::span<const u8> binary, bool sanitize_mul) {
    if (!IsUsable() || !precompiled_file.IsOpen() || binary.empty()) {
        return;
    }
    const u32 binary_length = static_cast<u32>(binary.size());
    const u64 start = precompiled_file.GetSize();
    if (!precompiled_file.Seek(0, SEEK_END) ||
        precompiled_file.WriteObject(PrecompiledEntryKind::Dump) != 1 ||
        precompiled_file.WriteObject(unique_identifier) != 1 ||
        precompiled_file.WriteObject(static_cast<u32>(binary_format)) != 1 ||
        precompiled_file.WriteObject(binary_length) != 1 ||
        precompiled_file.WriteArray(binary.data(), binary.size()) != binary.size() ||
        precompiled_file.WriteObject(PrecompiledEntryKind::Decompiled) != 1 ||
        precompiled_file.WriteObject(unique_identifier) != 1 ||
        precompiled_file.WriteObject(static_cast<u8>(sanitize_mul)) != 1 ||
        precompiled_file.WriteObject(u32{0}) != 1 || !precompiled_file.Flush()) {
        LOG_ERROR(Render_OpenGL, "Could not append program {:016x}", unique_identifier);
        TrimTail(precompiled_file, start);
        return;
    }
#if defined(__linux__) && !defined(HAVE_LIBRETRO_VFS)
    if (!program_sync) {
        program_sync = std::make_unique<ProgramSync>();
    }
    program_sync->Request(precompiled_file.GetFd());
#endif
}

bool ShaderDiskCache::IsUsable() const {
    return tried_to_load && Settings::values.use_disk_shader_cache;
}

FileUtil::IOFile ShaderDiskCache::AppendTransferableFile() {
    if (!EnsureDirectories())
        return {};

    const auto transferable_path{GetTransferablePath()};
    const bool existed = FileUtil::Exists(transferable_path);

#ifdef HAVE_LIBRETRO_VFS
    // LibRetro's VFS maps "ab+" to RETRO_VFS_FILE_ACCESS_UPDATE_EXISTING, which
    // uses "r+b" internally and fails if the file doesn't exist. Pre-create it.
    if (!existed) {
        FileUtil::CreateEmptyFile(transferable_path);
    }
#endif

    FileUtil::IOFile file(transferable_path, "ab+");
    if (!file.IsOpen()) {
        LOG_ERROR(Render_OpenGL, "Failed to open transferable cache in path={}", transferable_path);
        return {};
    }
    if (!existed || file.GetSize() == 0) {
        // If the file didn't exist, write its version
        if (file.WriteObject(NativeVersion) != 1) {
            LOG_ERROR(Render_OpenGL, "Failed to write transferable cache version in path={}",
                      transferable_path);
            return {};
        }
    }
    return file;
}

FileUtil::IOFile ShaderDiskCache::AppendPrecompiledFile(bool write_header) {
    if (!EnsureDirectories())
        return {};

#if defined(__linux__) && !defined(HAVE_LIBRETRO_VFS)
    // Lock the directory before opening its file. A concurrent compactor renames
    // files, so an inode lock on the old .bin alone would not protect appends.
    if (!separable && directory_lock < 0) {
        directory_lock = open(GetPrecompiledShaderDir().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (directory_lock < 0 || flock(directory_lock, LOCK_SH) != 0) {
            LOG_WARNING(Render_OpenGL, "Could not lock shader cache directory");
        }
    }
#endif
    const auto precompiled_path{GetPrecompiledPath()};
    const bool existed = FileUtil::Exists(precompiled_path);

#ifdef HAVE_LIBRETRO_VFS
    // LibRetro's VFS maps "ab+" to RETRO_VFS_FILE_ACCESS_UPDATE_EXISTING, which
    // uses "r+b" internally and fails if the file doesn't exist. Pre-create it.
    if (!existed) {
        FileUtil::CreateEmptyFile(precompiled_path);
    }
#endif

    FileUtil::IOFile file(precompiled_path, "ab+");
    if (!file.IsOpen()) {
        LOG_ERROR(Render_OpenGL, "Failed to open precompiled cache in path={}", precompiled_path);
        return {};
    }

    // If the file didn't exist, write its version
    if (write_header && (!existed || file.GetSize() == 0)) {
        const auto hash{GetShaderCacheVersionHash()};
        if (file.WriteArray(hash.data(), hash.size()) != hash.size()) {
            LOG_ERROR(Render_OpenGL, "Failed to write precompiled cache version in path={}",
                      precompiled_path);
            return {};
        }
    }
    return file;
}

void ShaderDiskCache::SavePrecompiledHeaderToVirtualPrecompiledCache() {
    const auto hash{GetShaderCacheVersionHash()};
    if (!SaveArrayToPrecompiled(hash.data(), hash.size())) {
        LOG_ERROR(
            Render_OpenGL,
            "Failed to write precompiled cache version hash to virtual precompiled cache file");
    }
}

void ShaderDiskCache::SaveVirtualPrecompiledFile() {
    decompressed_precompiled_cache_offset = 0;
    const auto compressed =
        Common::Compression::CompressDataZSTDDefault(decompressed_precompiled_cache);

    const auto precompiled_path{GetPrecompiledPath()};

#ifdef HAVE_LIBRETRO_VFS
    const bool existed = FileUtil::Exists(precompiled_path);
    if (!existed) {
        FileUtil::CreateEmptyFile(precompiled_path);
    }
#endif

    precompiled_file.Close();
    if (!FileUtil::Delete(GetPrecompiledPath())) {
        LOG_ERROR(Render_OpenGL, "Failed to invalidate precompiled file={}", GetPrecompiledPath());
    }
    precompiled_file = AppendPrecompiledFile(!separable);

    if (precompiled_file.WriteBytes(compressed.data(), compressed.size()) != compressed.size()) {
        LOG_ERROR(Render_OpenGL, "Failed to write precompiled cache version in path={}",
                  precompiled_path);
        return;
    }

    precompiled_file.Flush();
}

bool ShaderDiskCache::EnsureDirectories() const {
    const auto CreateDir = [](const std::string& dir) {
        if (!FileUtil::CreateDir(dir)) {
            LOG_ERROR(Render_OpenGL, "Failed to create directory={}", dir);
            return false;
        }
        return true;
    };

    return CreateDir(FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir)) &&
           CreateDir(GetBaseDir()) && CreateDir(GetTransferableDir()) &&
           CreateDir(GetPrecompiledDir()) && CreateDir(GetPrecompiledShaderDir());
}

std::string ShaderDiskCache::GetTransferablePath() {
    return FileUtil::SanitizePath(GetTransferableDir() + DIR_SEP_CHR + GetTitleID() + ".bin");
}

std::string ShaderDiskCache::GetPrecompiledPath() {
    return FileUtil::SanitizePath(GetPrecompiledShaderDir() + DIR_SEP_CHR + GetTitleID() + ".bin");
}

std::string ShaderDiskCache::GetTransferableDir() const {
    return GetBaseDir() + DIR_SEP "transferable";
}

std::string ShaderDiskCache::GetPrecompiledDir() const {
    return GetBaseDir() + DIR_SEP "precompiled";
}

std::string ShaderDiskCache::GetPrecompiledShaderDir() const {
    if (separable) {
        return GetPrecompiledDir() + DIR_SEP "separable";
    }
    return GetPrecompiledDir() + DIR_SEP "conventional";
}

std::string ShaderDiskCache::GetBaseDir() const {
    return FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir) + DIR_SEP "opengl";
}

u64 ShaderDiskCache::GetProgramID() const {
    return program_id;
}

std::string ShaderDiskCache::GetTitleID() {
    if (!title_id.empty()) {
        return title_id;
    }
    title_id = fmt::format("{:016X}", GetProgramID());
    return title_id;
}

} // namespace OpenGL
