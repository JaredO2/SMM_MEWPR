#pragma once
#include <complex>
#include <vector>

namespace polyphony {

/**
 * @brief Compute an in-place discrete Fourier transform.
 * @param x Input value or array.
 * @param inverse Inverse.
 */
void fft(std::vector<std::complex<double>>& x, bool inverse=false);
}
