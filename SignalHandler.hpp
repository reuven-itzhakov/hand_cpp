#pragma once

#include <csignal>

/**
 * @brief RAII POSIX signal guard for graceful termination on `SIGINT` and `SIGTERM`.
 *
 * @par Architecture & OS Interface:
 * - Installs an async-signal-safe handler via POSIX `sigaction(2)` without `SA_RESTART` so
 *   blocking system calls (such as V4L2 camera frame reads) abort immediately with `EINTR`
 *   when `SIGINT` (Ctrl+C) or `SIGTERM` arrives, allowing clean hardware teardown.
 * - Restores the previous signal dispositions automatically upon destruction.
 *
 * @note Singleton state constraint: Because POSIX `sa_handler` has signature `void(int)` with no
 *       user context pointer, `stop_flag_` and `last_signal_` are process-wide `static` fields.
 *       At most one `SignalHandler` instance should be active at a time.
 * @note Async-signal vs. multi-thread caveat: `volatile std::sig_atomic_t` guarantees
 *       async-signal-safety on the interrupted thread and prevents compiler loop hoisting,
 *       though in multi-threaded processes (e.g., with TFLite worker threads) signals may be
 *       delivered to any thread unless masked on workers via `pthread_sigmask`.
 */
class SignalHandler {
public:
    /**
     * @brief Resets stop/signal flags and registers POSIX `SIGINT` and `SIGTERM` handlers.
     *
     * @post `stop_flag_ == 0`, `last_signal_ == 0`, `installed_ == true`, and prior signal
     *       actions are saved in `old_sigint_` and `old_sigterm_`.
     * @throws std::runtime_error if either `::sigaction` call fails (rolls back `SIGINT` if `SIGTERM` fails).
     */
    SignalHandler();

    /**
     * @brief Restores the original `SIGINT` and `SIGTERM` dispositions saved at construction.
     *
     * @post Previous signal handlers are reinstated whenever `installed_` is `true`.
     */
    ~SignalHandler();

    // Disallow copying to prevent duplicate restoration or split ownership of global signal state
    SignalHandler(const SignalHandler&) = delete;
    SignalHandler& operator=(const SignalHandler&) = delete;

    /**
     * @brief Checks whether the main loop should continue running.
     *
     * @return `true` while neither `SIGINT` nor `SIGTERM` has been caught (`stop_flag_ == 0`).
     */
    bool shouldRun() const noexcept;

    /**
     * @brief Returns the numeric ID of the most recently caught signal.
     *
     * @return Signal number (e.g., `SIGINT` or `SIGTERM`), or `0` if no signal was received.
     */
    int receivedSignal() const noexcept;

private:
    /**
     * @brief Async-signal-safe `sigaction` callback invoked by the kernel on `SIGINT`/`SIGTERM`.
     *
     * @param signum Signal number delivered by the OS (`SIGINT` or `SIGTERM`).
     * @note Only performs scalar writes to `volatile std::sig_atomic_t` (strictly async-signal-safe).
     */
    static void handleSignal(int signum) noexcept;

    static volatile std::sig_atomic_t stop_flag_;   // 0 while running, set to 1 upon signal receipt
    static volatile std::sig_atomic_t last_signal_; // Last signal number caught (0 if none)

    struct sigaction old_sigint_{};  // Saved previous SIGINT action restored on destruction/rollback
    struct sigaction old_sigterm_{}; // Saved previous SIGTERM action restored on destruction
    bool installed_ = false;         // Guards destructor against restoring uninitialized sigaction structs
};