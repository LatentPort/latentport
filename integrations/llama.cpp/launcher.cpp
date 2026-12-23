// No runtime dependencies beyond Windows. Forward the original command line,
// never a shell command, so paths and prompt arguments retain their quoting.
#define NOMINMAX
#include <windows.h>
#include <cwchar>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static fs::path native_server(const fs::path & self) {
    DWORD length = GetEnvironmentVariableW(L"PATH", nullptr, 0);
    std::vector<wchar_t> buf(length);
    if (!length || GetEnvironmentVariableW(L"PATH", buf.data(), length) >= length) return {};
    std::wstring path(buf.data());
    for (size_t begin = 0; begin < path.size();) {
        size_t end = path.find(L';', begin);
        auto dir = path.substr(begin, end - begin);
        begin = end == std::wstring::npos ? path.size() : end + 1;
        if (dir.size() >= 2 && dir.front() == L'"' && dir.back() == L'"')
            dir = dir.substr(1, dir.size() - 2);
        if (!fs::path(dir).is_absolute()) continue;
        fs::path candidate = fs::path(dir) / "llama-server.exe";
        std::error_code ec;
        if (!fs::is_regular_file(candidate, ec) || fs::equivalent(candidate, self, ec) || ec) continue;
        // Ignore any other release of this dispatcher on PATH.
        if (fs::exists(candidate.parent_path().parent_path() / ".lptune-install", ec)) continue;
        return candidate;
    }
    return {};
}

static BOOL WINAPI wait_for_child(DWORD kind) {
    return kind == CTRL_C_EVENT || kind == CTRL_BREAK_EVENT;
}

int wmain(int argc, wchar_t **argv) {
    std::vector<wchar_t> path(32768);
    DWORD n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
    if (!n || n == path.size()) return 1;
    fs::path self(path.data());
    auto home = self.parent_path().parent_path();
    bool enabled = false;
    for (int i = 1; i < argc; ++i) {
        if (!wcscmp(argv[i], L"--lptune") || !wcsncmp(argv[i], L"--lptune=", 9) || !wcsncmp(argv[i], L"--lptune-strength", 17)) enabled = true;
    }
    auto server = enabled ? fs::path{} : native_server(self);
    if (server.empty()) {
        server = home / "llama-server.exe";
        if (enabled && !SetEnvironmentVariableW(L"LATENTPORT_HOME", (home / "cache").c_str())) return 1;
    }
    // Keep the original argument tail, substituting only the program name.
    const wchar_t *tail = GetCommandLineW();
    bool quoted = false;
    while (*tail && (quoted || (*tail != L' ' && *tail != L'\t'))) {
        if (*tail == L'"') quoted = !quoted;
        ++tail;
    }
    std::wstring command = L"\"" + server.wstring() + L"\"" + tail;
    PROCESS_INFORMATION process{};
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    if (!CreateProcessW(server.c_str(), command.data(), nullptr, nullptr, TRUE, 0,
                        nullptr, nullptr, &startup, &process)) {
        DWORD error = GetLastError();
        std::wcerr << L"Failed to launch " << server << L" (Windows error " << error << L")\n";
        return 1;
    }
    CloseHandle(process.hThread);
    SetConsoleCtrlHandler(wait_for_child, TRUE);
    DWORD code = 1;
    if (WaitForSingleObject(process.hProcess, INFINITE) == WAIT_OBJECT_0)
        GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hProcess);
    return static_cast<int>(code);
}
