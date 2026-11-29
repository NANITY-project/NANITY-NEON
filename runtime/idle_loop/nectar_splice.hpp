#pragma once
// =============================================================================
// nectar_splice.hpp — Mid-stream injection support (NECTAR idle-loop doc
// §7, §8 build-order step 5).
//
// The doc frames mid-stream injection as the riskiest piece of the whole
// design ("no clean tick boundary anymore... the part most likely to be
// fragile"). That risk is real for an async/batched generation loop, but
// run_idle_loop() (NEON.cpp) is a plain synchronous token-at-a-time loop —
// which means there already IS a clean boundary to inject at: between
// finishing one token's forward pass and sampling the next. No pausing or
// interrupting in-flight work is actually required here; "splice" just
// means "forward some extra tokens through the model before you sample
// the next one," using the exact same ensure_cache_room()/forward
// machinery already used for regular generation.
//
// What IS still worth getting right, and what this header actually
// contains, is the bookkeeping: injected tokens become live cache
// positions exactly like generated ones, so they must be tracked in the
// same aging-buffer structure that feeds eviction-to-disk (§5.1) with the
// same one-entry-per-position invariant — get that wrong and either the
// disk store silently loses injected content, or the eviction accounting
// (discard count vs. aging.size()) drifts and the whole idle loop's memory
// bookkeeping becomes wrong in a way that's hard to notice until much
// later. That's the part this header exists to get right and keep
// testable independent of any model or live vision backend.
//
// Convention for injected content in the aging buffer: rather than trying
// to reuse the streaming per-token decoder (Tokenizer::decode_one, which
// has internal state for reconstructing partial UTF-8 sequences from
// *displayed* generation output and should not be fed silent, non-spoken
// injected tokens), an injected chunk of N tokens is pushed as N aging
// entries: the full annotation text on the FIRST entry, empty strings on
// the rest. This keeps the "one aging entry per live cache position"
// invariant exactly true (so eviction discard-count bookkeeping never
// drifts) without needing token-level granularity on text we already have
// as one known string — and it means the eviction-to-disk log reads the
// annotation at the position where it began, not scattered/duplicated.
// =============================================================================
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#if defined(__unix__) || defined(__APPLE__)
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace mstream {

// Pushes an injected chunk into an aging buffer using the convention above.
// `aging` must be the same deque<string> used for regular per-token pushes
// (NEON.cpp's run_idle_loop) — after this call its size grows by exactly
// token_count, matching token_count new live cache positions having been
// added, which is what keeps ensure_cache_room()'s discard count valid
// against aging.size() regardless of whether the positions came from
// generation or injection.
inline void push_injected_text(std::deque<std::string>& aging,
                                size_t token_count,
                                const std::string& text) {
    if (token_count == 0) return;
    aging.push_back(text);
    for (size_t i = 1; i < token_count; ++i)
        aging.push_back("");
}

// Wall-clock cadence gate for polling an intermittent source (vision) from
// inside a tight per-token loop, without coupling the poll rate to
// generation speed (which varies with hardware/model size — a token-count
// based cadence would poll faster on a fast machine for no reason). Pure
// and clock-injectable so it's testable without sleeping in real tests.
class IntervalGate {
public:
    explicit IntervalGate(std::chrono::milliseconds interval)
        : interval_(interval), last_(std::chrono::steady_clock::time_point::min()) {}

    // True at most once per `interval`; calling this IS what starts the
    // next interval (so call it exactly once per loop iteration where you
    // intend to act on a true result — checking without consuming is not
    // supported, matching how the idle loop actually uses it).
    bool ready(std::chrono::steady_clock::time_point now) {
        if (last_ == std::chrono::steady_clock::time_point::min() || now - last_ >= interval_) {
            last_ = now;
            return true;
        }
        return false;
    }

private:
    std::chrono::milliseconds interval_;
    std::chrono::steady_clock::time_point last_;
};

// -----------------------------------------------------------------------------
// SpliceQueue — events that arrive from OUTSIDE the generation loop (a typed
// line, a vision delta, a tool result) and must be spliced into the stream at
// the next token boundary. Thread-safe so a stdin reader / vision thread can
// push while the loop pops.
//
// Priority: a User event always pops before any other kind (a person waiting
// on an answer outranks a background observation), FIFO within each class.
// The loop decides WHEN to splice (e.g. at a sentence boundary); this class
// only decides WHAT is next, which keeps it testable without a model.
// -----------------------------------------------------------------------------
enum class SpliceKind { User, Vision, Tool, System };

struct SpliceEvent {
    SpliceKind kind = SpliceKind::System;
    std::string text;
    std::chrono::steady_clock::time_point at{};
};

class SpliceQueue {
public:
    void push(SpliceKind kind, std::string text) {
        std::lock_guard<std::mutex> lk(m_);
        q_.push_back(SpliceEvent{kind, std::move(text), std::chrono::steady_clock::now()});
    }
    bool has_user() const {
        std::lock_guard<std::mutex> lk(m_);
        for (const auto& e : q_) if (e.kind == SpliceKind::User) return true;
        return false;
    }
    // Oldest User event, if any.
    bool try_pop_user(SpliceEvent& out) {
        std::lock_guard<std::mutex> lk(m_);
        for (auto it = q_.begin(); it != q_.end(); ++it)
            if (it->kind == SpliceKind::User) { out = std::move(*it); q_.erase(it); return true; }
        return false;
    }
    // Oldest non-User event, if any.
    bool try_pop_other(SpliceEvent& out) {
        std::lock_guard<std::mutex> lk(m_);
        for (auto it = q_.begin(); it != q_.end(); ++it)
            if (it->kind != SpliceKind::User) { out = std::move(*it); q_.erase(it); return true; }
        return false;
    }
    size_t size() const { std::lock_guard<std::mutex> lk(m_); return q_.size(); }

private:
    mutable std::mutex m_;
    std::deque<SpliceEvent> q_;
};

// Starts (once per process) a detached thread that turns every non-empty line
// on `in` into a User event. Returns false if a pump was already started.
inline bool start_stdin_pump(SpliceQueue& q, std::istream& in = std::cin) {
    static bool started = false;
    if (started) return false;
    started = true;
    std::thread([&q, &in] {
        std::string line;
        while (std::getline(in, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (!line.empty()) q.push(SpliceKind::User, line);
        }
    }).detach();
    return true;
}

// Tails a text file: every COMPLETE line appended to `path` after this call
// becomes a User event (the file is created if missing). A second input route
// that does not depend on the terminal, e.g. from another shell:
//     echo "what about the Cold War?" >> neon.in
// A writer caught mid-line is waited out (only newline-terminated lines are
// taken), and truncating the file ("> neon.in") restarts from the top.
inline bool start_file_pump(SpliceQueue& q, const std::string& path) {
    static bool started = false;
    if (started) return false;
    started = true;
    { std::ofstream touch(path, std::ios::app); }
    std::thread([&q, path] {
        std::ifstream f(path);
        f.seekg(0, std::ios::end);
        std::streampos pos = f.tellg();
        std::string line;
        for (;;) {
            std::error_code ec;
            const auto size = std::filesystem::file_size(path, ec);
            if (!ec && (std::streamoff)size < (std::streamoff)pos) { f.clear(); f.seekg(0); pos = 0; }   // truncated
            f.clear();
            f.seekg(pos);
            if (std::getline(f, line) && !f.eof()) {                  // complete line (newline seen)
                pos = f.tellg();
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                if (!line.empty()) q.push(SpliceKind::User, line);
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
    }).detach();
    return true;
}

// -----------------------------------------------------------------------------
// Optional: stop the terminal echoing what the user types. While the loop is
// printing, echoed keystrokes land in the middle of the model's text. With echo
// off the typed line is shown once, cleanly, as "[USER] ..." when it is spliced.
// Line editing (backspace) still works; only the echo is turned off. The original
// terminal settings are restored on normal exit AND on Ctrl-C / SIGTERM / SIGHUP,
// so the shell is never left with invisible typing.
// -----------------------------------------------------------------------------
#if defined(__unix__) || defined(__APPLE__)
namespace detail {
inline struct termios& saved_tio() { static struct termios t; return t; }
inline volatile std::sig_atomic_t& tio_active() { static volatile std::sig_atomic_t a = 0; return a; }
inline void restore_tty() {
    if (tio_active()) { tcsetattr(STDIN_FILENO, TCSANOW, &saved_tio()); tio_active() = 0; }
}
inline void on_fatal_signal(int sig) {
    restore_tty();               // tcsetattr is async-signal-safe
    std::signal(sig, SIG_DFL);
    std::raise(sig);             // then die the way the signal intended
}
} // namespace detail

inline bool disable_tty_echo() {
    if (!isatty(STDIN_FILENO)) return false;
    if (detail::tio_active()) return true;
    struct termios t;
    if (tcgetattr(STDIN_FILENO, &t) != 0) return false;
    detail::saved_tio() = t;
    t.c_lflag &= ~(tcflag_t)ECHO;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &t) != 0) return false;
    detail::tio_active() = 1;
    std::atexit(detail::restore_tty);
    struct sigaction sa;
    sa.sa_handler = detail::on_fatal_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    for (int sig : {SIGINT, SIGTERM, SIGHUP, SIGQUIT}) sigaction(sig, &sa, nullptr);
    return true;
}
#else
inline bool disable_tty_echo() { return false; }
#endif

// -----------------------------------------------------------------------------
// A real input line, like a chat prompt: the last terminal row is reserved for
// "> what you are typing" and the model's output scrolls in the rows above it
// (an ANSI scroll region). You always SEE what you type, nothing the model prints
// can land inside it, and Enter sends the line as a User event.
//
//   - terminal goes to raw-ish mode (no echo, no line buffering); Ctrl-C still works
//   - backspace / Ctrl-U edit the line; arrow keys and other escape sequences are ignored
//   - the terminal (modes + scroll region) is restored on normal exit, Ctrl-C, SIGTERM, SIGHUP
//   - resizing the window re-fits it
// Needs stdin AND stdout to be terminals; otherwise start_input_line() returns false
// and the caller falls back to start_stdin_pump().
// Output must be plain text from the main thread (no cursor-control escapes of its own).
// -----------------------------------------------------------------------------
#if defined(__unix__) || defined(__APPLE__)
namespace detail {
struct InputLineState {
    struct termios saved {};
    volatile std::sig_atomic_t active = 0;
    int rows = 24, cols = 80;
    std::string buf;                 // UTF-8
    std::mutex m;
    char teardown[48] = {0};
    size_t teardown_len = 0;
};
inline InputLineState& ils() { static InputLineState s; return s; }

inline void il_write(const std::string& s) {
    size_t off = 0;
    while (off < s.size()) {
        ssize_t n = ::write(STDOUT_FILENO, s.data() + off, s.size() - off);
        if (n <= 0) break;
        off += (size_t)n;
    }
}
// caller holds the lock
inline void il_set_teardown_locked() {
    auto& S = ils();
    int n = std::snprintf(S.teardown, sizeof(S.teardown), "\033[r\033[%d;1H\033[2K", S.rows);
    S.teardown_len = n > 0 ? (size_t)n : 0;
}
inline void il_apply_region_locked() {
    auto& S = ils();
    il_write("\033[1;" + std::to_string(S.rows - 1) + "r" + "\033[" + std::to_string(S.rows - 1) + ";1H");
}
inline void il_draw_locked() {
    auto& S = ils();
    std::string shown;
    if (S.buf.empty()) {
        shown = "\033[2mtype a message and press Enter\033[0m";
    } else {
        shown = S.buf;
        const size_t maxw = S.cols > 4 ? (size_t)S.cols - 3 : 1;      // keep the tail of a long line
        if (shown.size() > maxw) {
            size_t cut = shown.size() - maxw;
            while (cut < shown.size() && ((unsigned char)shown[cut] & 0xC0) == 0x80) ++cut;
            shown = shown.substr(cut);
        }
    }
    // save cursor, jump to the reserved row, clear it, draw, restore cursor: one write, so output
    // from the main thread can never land in the middle of it
    il_write(std::string("\033") + "7" + "\033[" + std::to_string(S.rows) + ";1H\033[2K> " + shown + "\033" + "8");
}
inline void il_restore() {
    auto& S = ils();
    if (S.active) {
        S.active = 0;
        ssize_t r = ::write(STDOUT_FILENO, S.teardown, S.teardown_len); (void)r;
        tcsetattr(STDIN_FILENO, TCSANOW, &S.saved);
    }
}
inline void il_on_fatal_signal(int sig) {
    il_restore();                      // write(2) and tcsetattr are async-signal-safe
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}
} // namespace detail

inline bool start_input_line(SpliceQueue& q) {
    auto& S = detail::ils();
    if (S.active) return true;
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) return false;
    struct winsize ws {};
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) != 0 || ws.ws_row < 5 || ws.ws_col < 20) return false;
    if (tcgetattr(STDIN_FILENO, &S.saved) != 0) return false;
    struct termios t = S.saved;
    t.c_lflag &= ~(tcflag_t)(ICANON | ECHO);      // ISIG stays on: Ctrl-C still interrupts
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &t) != 0) return false;
    {
        std::lock_guard<std::mutex> lk(S.m);
        S.rows = ws.ws_row; S.cols = ws.ws_col;
        detail::il_set_teardown_locked();
        detail::il_apply_region_locked();
        detail::il_draw_locked();
    }
    S.active = 1;
    std::atexit(detail::il_restore);
    struct sigaction sa;
    sa.sa_handler = detail::il_on_fatal_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    for (int sig : {SIGINT, SIGTERM, SIGHUP, SIGQUIT}) sigaction(sig, &sa, nullptr);

    std::thread([&q] {
        auto& S = detail::ils();
        for (;;) {
            struct winsize w {};
            if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0 && w.ws_row >= 5 && (w.ws_row != S.rows || w.ws_col != S.cols)) {
                std::lock_guard<std::mutex> lk(S.m);                      // window resized: re-fit
                S.rows = w.ws_row; S.cols = w.ws_col;
                detail::il_set_teardown_locked();
                detail::il_apply_region_locked();
                detail::il_draw_locked();
            }
            struct pollfd pf { STDIN_FILENO, POLLIN, 0 };
            if (poll(&pf, 1, 200) <= 0) continue;
            unsigned char c;
            if (read(STDIN_FILENO, &c, 1) <= 0) break;                    // EOF
            if (c == 0x1b) {                                              // escape sequence (arrows etc.): swallow it
                struct pollfd p2 { STDIN_FILENO, POLLIN, 0 };
                if (poll(&p2, 1, 20) > 0) {
                    unsigned char b;
                    if (read(STDIN_FILENO, &b, 1) > 0 && (b == '[' || b == 'O')) {
                        for (int i = 0; i < 8; ++i) {
                            struct pollfd p3 { STDIN_FILENO, POLLIN, 0 };
                            if (poll(&p3, 1, 20) <= 0) break;
                            unsigned char f;
                            if (read(STDIN_FILENO, &f, 1) <= 0) break;
                            if (f >= 0x40 && f <= 0x7e) break;
                        }
                    }
                }
                continue;
            }
            std::string line;
            bool send = false;
            {
                std::lock_guard<std::mutex> lk(S.m);
                if (c == '\r' || c == '\n') {
                    line = S.buf; S.buf.clear(); send = true;
                } else if (c == 0x7f || c == 0x08) {                      // backspace: drop one UTF-8 character
                    while (!S.buf.empty()) {
                        unsigned char b = (unsigned char)S.buf.back();
                        S.buf.pop_back();
                        if ((b & 0xC0) != 0x80) break;
                    }
                } else if (c == 0x15) {                                   // Ctrl-U: clear the line
                    S.buf.clear();
                } else if (c >= 0x20 && S.buf.size() < 2000) {
                    S.buf.push_back((char)c);
                }
                detail::il_draw_locked();
            }
            if (send) {
                while (!line.empty() && (line.back() == ' ' || line.back() == '\r')) line.pop_back();
                if (!line.empty()) q.push(SpliceKind::User, line);
            }
        }
    }).detach();
    return true;
}
#else
inline bool start_input_line(SpliceQueue&) { return false; }
#endif

} // namespace mstream