// runtime/platform.h on Windows (Win32).
#include "platform.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>
#include <shellapi.h>

#include <SDL3/SDL.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

namespace platform {

static std::string wide_to_utf8(const wchar_t *w) {
    if (!w || !*w) return "";
    int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) return "";
    std::string out((size_t)len - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), len, nullptr, nullptr);
    return out;
}

static std::wstring utf8_to_wide(const std::string &s) {
    if (s.empty()) return L"";
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (len <= 1) return L"";
    std::wstring out((size_t)len - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), len);
    return out;
}

std::string exe_path() {
    wchar_t buf[MAX_PATH * 4];
    DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
    if (n == 0 || n >= sizeof(buf) / sizeof(buf[0])) return "";
    buf[n] = L'\0';
    return wide_to_utf8(buf);
}

std::string app_data_dir() {
    PWSTR p = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_RoamingAppData, 0, nullptr, &p)) && p) {
        std::string out = wide_to_utf8(p) + "/3dsrecomp";
        CoTaskMemFree(p);
        return out;
    }
    return "./3dsrecomp";
}

const char *module_suffix() { return ".dll"; }

void open_folder(const std::string &path) {
    std::wstring wp = utf8_to_wide(path);
    ShellExecuteW(nullptr, L"open", wp.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

std::string device_name() {
    wchar_t buf[256];
    DWORD sz = (DWORD)(sizeof(buf) / sizeof(buf[0]));
    if (GetComputerNameExW(ComputerNameDnsHostname, buf, &sz) && sz > 0) return wide_to_utf8(buf);
    return "Windows";
}

void set_thread_interactive() { SDL_SetCurrentThreadPriority(SDL_THREAD_PRIORITY_HIGH); }

void set_thread_name(const char *name) {
    if (!name || !*name) return;
    std::wstring wn = utf8_to_wide(name);
    SetThreadDescription(GetCurrentThread(), wn.c_str());
}

std::string thread_cpu_report(double span_s) {
    (void)span_s;
    return "";
}

uint64_t thread_handle(void *t) {
    if (!t) return 0;
    return (uint64_t)GetThreadId((HANDLE)t);
}

bool is_current_thread(uint64_t handle) { return handle != 0 && handle == (uint64_t)GetCurrentThreadId(); }

int sample_thread_pcs(uint64_t handle, uint64_t *pcs, int max) {
    if (!handle || max <= 0 || is_current_thread(handle)) return 0;
    HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, (DWORD)handle);
    if (!th) return 0;
    int n = 0;
    if (SuspendThread(th) != (DWORD)-1) {
        CONTEXT ctx{};
        ctx.ContextFlags = CONTEXT_CONTROL;
        if (GetThreadContext(th, &ctx)) {
#if defined(_M_X64) || defined(__x86_64__)
            pcs[n++] = (uint64_t)ctx.Rip;
#elif defined(_M_ARM64) || defined(__aarch64__)
            pcs[n++] = (uint64_t)ctx.Pc;
#endif
        }
        ResumeThread(th);
    }
    CloseHandle(th);
    return n;
}

uint64_t fault_pc(void *) { return 0; }
bool can_single_step() { return false; }
void set_single_step(void *, bool) {}

namespace {
uintptr_t g_arena_base = 0;
size_t g_arena_size = 0;

LONG CALLBACK arena_veh(EXCEPTION_POINTERS *ep) {
    if (!ep || !ep->ExceptionRecord || ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION)
        return EXCEPTION_CONTINUE_SEARCH;
    if (ep->ExceptionRecord->NumberParameters < 2) return EXCEPTION_CONTINUE_SEARCH;
    uintptr_t addr = (uintptr_t)ep->ExceptionRecord->ExceptionInformation[1];
    if (addr < g_arena_base || addr >= g_arena_base + g_arena_size) return EXCEPTION_CONTINUE_SEARCH;
    uintptr_t chunk = addr & ~uintptr_t(0xFFFF);
    size_t len = std::min<size_t>(0x10000, (g_arena_base + g_arena_size) - chunk);
    if (VirtualAlloc((void *)chunk, len, MEM_COMMIT, PAGE_READWRITE)) return EXCEPTION_CONTINUE_EXECUTION;
    return EXCEPTION_CONTINUE_SEARCH;
}
}  // namespace

void *win32_reserve_guest_memory(size_t size) {
    void *p = VirtualAlloc(nullptr, size, MEM_RESERVE, PAGE_NOACCESS);
    if (!p) return nullptr;
    g_arena_base = (uintptr_t)p;
    g_arena_size = size;
    AddVectoredExceptionHandler(1, arena_veh);
    return p;
}

}  // namespace platform

namespace uiview {
bool keep_filling(struct SDL_Renderer *) { return false; }
}  // namespace uiview
