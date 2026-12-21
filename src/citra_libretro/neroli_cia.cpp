// Neroli CIA installation entry point.  The frontend loads this shared
// library for games anyway; run.py can call this function for a .cia file
// without starting the renderer.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "common/file_util.h"
#include "core/core.h"
#include "core/hle/service/am/am.h"

extern "C" __attribute__((visibility("default"))) int neroli_install_cia(const char* path) {
    if (path == nullptr || *path == '\0') {
        std::fprintf(stderr, "ERROR missing CIA path\n");
        return 2;
    }

    const char* save = std::getenv("NEROLI_SAVE");
    std::string user_path = save && *save ? std::string(save) + "/Azahar/"
                                           : "/data/banana/neroli/userdata/save/Azahar/";
    FileUtil::SetUserPath(user_path);

    const auto status = Service::AM::InstallCIA(path, [](u64 written, u64 total) {
        if (total != 0) {
            std::fprintf(stderr, "PROGRESS %llu%%\n",
                         static_cast<unsigned long long>(written * 100 / total));
        }
    });

    switch (status) {
    case Service::AM::InstallStatus::Success:
        std::fprintf(stderr, "INSTALLED %s\n", path);
        return 0;
    case Service::AM::InstallStatus::ErrorFileNotFound:
        std::fprintf(stderr, "ERROR file not found\n");
        return 3;
    case Service::AM::InstallStatus::ErrorFailedToOpenFile:
        std::fprintf(stderr, "ERROR cannot open file\n");
        return 3;
    case Service::AM::InstallStatus::ErrorEncrypted:
        std::fprintf(stderr, "ERROR encrypted CIA; decrypt it first\n");
        return 4;
    case Service::AM::InstallStatus::ErrorInvalid:
        std::fprintf(stderr, "ERROR invalid CIA\n");
        return 4;
    case Service::AM::InstallStatus::ErrorAborted:
        std::fprintf(stderr, "ERROR install aborted\n");
        return 5;
    default:
        std::fprintf(stderr, "ERROR install status %d\n", static_cast<int>(status));
        return 5;
    }
}
