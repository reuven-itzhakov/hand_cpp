#include "SignalHandler.hpp"

#include <cstring>
#include <stdexcept>

// Process-wide async-signal-safe state shared between OS signal handler and main loop polling
volatile std::sig_atomic_t SignalHandler::stop_flag_ = 0;
volatile std::sig_atomic_t SignalHandler::last_signal_ = 0;

/**
 * @brief Initializes signal flags and installs non-restarting `sigaction` handlers for `SIGINT` and `SIGTERM`.
 *
 * Clears `SA_RESTART` (`sa_flags = 0`) so blocking I/O (e.g., V4L2 camera capture) breaks out
 * immediately with `EINTR` rather than restarting transparently after signal delivery.
 *
 * @post `installed_ == true` and both `SIGINT` and `SIGTERM` route to `handleSignal`.
 * @throws std::runtime_error if `sigaction(SIGINT)` or `sigaction(SIGTERM)` fails; if `SIGTERM`
 *         registration fails, `SIGINT` is rolled back to `old_sigint_` before throwing.
 */
SignalHandler::SignalHandler() {
    // Reset static flags in case a prior SignalHandler lifecycle exited earlier in the process
    stop_flag_ = 0;
    last_signal_ = 0;

    // Zero-initialize full struct sigaction (including platform-specific fields like sa_restorer)
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_handler = &SignalHandler::handleSignal;
    // Empty signal mask: do not block additional signals (current signal is blocked by default)
    sigemptyset(&sa.sa_mask);
    // Omit SA_RESTART so blocking syscalls (e.g., V4L2 frame read) wake up immediately on signal
    sa.sa_flags = 0;

    // Register SIGINT handler while backing up the prior action for RAII restoration
    if (::sigaction(SIGINT, &sa, &old_sigint_) < 0) {
        throw std::runtime_error("Failed to register SIGINT handler via sigaction");
    }

    // Register SIGTERM handler; manually roll back SIGINT on failure because destructor will not run
    if (::sigaction(SIGTERM, &sa, &old_sigterm_) < 0) {
        ::sigaction(SIGINT, &old_sigint_, nullptr);
        throw std::runtime_error("Failed to register SIGTERM handler via sigaction");
    }

    // Mark both handlers active only after both sigaction calls succeed
    installed_ = true;
}

/**
 * @brief Restores the original `SIGINT` and `SIGTERM` handlers saved during construction.
 *
 * @post Process signal dispositions match their pre-construction state when `installed_` was `true`.
 */
SignalHandler::~SignalHandler() {
    if (installed_) {
        ::sigaction(SIGINT, &old_sigint_, nullptr);
        ::sigaction(SIGTERM, &old_sigterm_, nullptr);
    }
}

/**
 * @brief Async-signal-safe OS callback recording the received signal and requesting shutdown.
 *
 * Writes `last_signal_` before `stop_flag_` so polling code observing `stop_flag_ != 0` sees
 * the corresponding signal number already stored (under volatile store ordering).
 *
 * @param signum Signal number passed by the Linux kernel (`SIGINT` or `SIGTERM`).
 */
void SignalHandler::handleSignal(int signum) noexcept {
    // Record signal ID first so main loop reads a valid signal once stop_flag_ flips
    last_signal_ = signum;
    stop_flag_ = 1;
}

/**
 * @brief Reports whether shutdown has not yet been requested by a signal.
 *
 * @return `true` if `stop_flag_ == 0`, `false` once `SIGINT` or `SIGTERM` has been handled.
 */
bool SignalHandler::shouldRun() const noexcept {
    // Volatile read prevents the compiler from hoisting the flag check out of polling loops
    return stop_flag_ == 0;
}

/**
 * @brief Returns the last signal number captured by `handleSignal()`.
 *
 * @return Caught POSIX signal number, or `0` if no signal has been delivered yet.
 */
int SignalHandler::receivedSignal() const noexcept {
    return static_cast<int>(last_signal_);
}