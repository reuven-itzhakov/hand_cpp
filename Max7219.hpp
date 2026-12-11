#pragma once

#include <cstdint>
#include <string>

/**
 * @brief Linux `spidev` userspace driver for a single MAX7219 8-digit 7-segment LED controller.
 *
 * @par Hardware & Protocol Overview:
 * - Communicates over Linux SPI (`SPI_MODE_0`, 8 bits/word, MSB-first 16-bit register frames)
 *   via `/dev/spidevX.Y` ioctl transfers (`SPI_IOC_MESSAGE(1)`).
 * - Configures the MAX7219 in no-decode mode (`REG_DECODE_MODE = 0x00`) with scan limit set to
 *   all 8 digits (`0x07`) and drives digit 0 (`REG_DIGIT_0 = 0x01`) for single-digit status output.
 *
 * @note Resource ownership (RAII): Owns a POSIX SPI device file descriptor (`fd_`). Copy operations
 *       are deleted to prevent double-close and aliased hardware access.
 * @note Thread safety: NOT thread-safe; concurrent calls across threads require external locking.
 */
class Max7219 {
public:
    /**
     * @brief Opens the Linux SPI device, configures SPI Mode 0, and initializes the MAX7219 registers.
     *
     * @param device_path Path to the Linux SPI character device (default: `"/dev/spidev0.0"`).
     * @param speed_hz    Maximum SPI clock frequency in Hz (default: `1000000` = 1 MHz; MAX7219 supports up to 10 MHz).
     *
     * @pre The `spidev` kernel driver is loaded and the calling user has R/W permissions on `device_path`.
     * @post `fd_ >= 0`, SPI Mode 0 (CPOL=0, CPHA=0) / 8-bit framing is active, all 8 digits are cleared,
     *       intensity is set to medium (`0x05`), and the IC is out of shutdown/display-test mode.
     * @throws std::runtime_error if opening `device_path`, configuring SPI ioctls, or writing init registers fails.
     */
    explicit Max7219(const std::string& device_path = "/dev/spidev0.0",
                     uint32_t speed_hz = 1000000);

    /**
     * @brief Blanks all 8 digits, puts the MAX7219 into low-power shutdown mode, and closes `fd_`.
     *
     * @note Swallows any SPI exceptions during teardown so destruction never terminates the process.
     */
    ~Max7219();

    // Prevent copying an instance that exclusively owns a POSIX file descriptor
    Max7219(const Max7219&) = delete;
    Max7219& operator=(const Max7219&) = delete;

    /**
     * @brief Displays a single decimal digit (`0`-`9`) on Digit 0 (rightmost display position).
     *
     * @param number Integer value to display; values outside `[0, 9]` safely fall back to `showDash()`.
     * @throws std::runtime_error if the underlying SPI transfer fails.
     */
    void showDigit(int number);

    /**
     * @brief Displays a center dash (`'-'`, segment G) on Digit 0 when no hand is detected.
     *
     * @throws std::runtime_error if the underlying SPI transfer fails.
     */
    void showDash();

    /**
     * @brief Blanks all 8 digit registers (`0x01` through `0x08`) by writing `0x00` to each.
     *
     * @throws std::runtime_error if any SPI register write fails.
     */
    void clear();

    /**
     * @brief Sets the LED PWM brightness level across all digits.
     *
     * @param intensity 4-bit brightness level in `[0x00, 0x0F]` (duty cycle 1/32 to 31/32);
     *                  values above `0x0F` are clamped to `0x0F`.
     * @throws std::runtime_error if the underlying SPI transfer fails.
     */
    void setIntensity(uint8_t intensity);

private:
    /**
     * @brief Transmits a single 16-bit `[register, data]` command frame to the MAX7219 over SPI.
     *
     * @param reg  8-bit MAX7219 register address (`0x00`..`0x0F`, sent first / MSB byte).
     * @param data 8-bit register payload (sent second / LSB byte; latched on CS rising edge).
     *
     * @pre `fd_ >= 0` refers to a configured `spidev` file descriptor.
     * @throws std::runtime_error if `ioctl(SPI_IOC_MESSAGE(1))` returns `< 0`.
     */
    void writeRegister(uint8_t reg, uint8_t data);

    int fd_ = -1;       // POSIX file descriptor for the open spidev device (-1 when uninitialized)
    uint32_t speed_hz_; // SPI clock rate in Hz applied to configuration and each transfer
};