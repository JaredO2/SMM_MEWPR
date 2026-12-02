#include "polyphony/Fft.h"
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace polyphony {
/**
 * @brief Compute an in-place discrete Fourier transform.
 * @param x Input value or array.
 * @param inverse Inverse.
 */
void fft(std::vector<std::complex<double>>& x, bool inverse) {
    const size_t n=x.size();
    if(n<2||(n&(n-1))!=0) throw std::runtime_error("FFT size must be a power of two");
    for(size_t i=1,j=0;i<n;i++) {
        size_t bit=n>>1;
        for(;j&bit;bit>>=1) j^=bit;
        j^=bit;
        if(i<j) std::swap(x[i],x[j]);
    }
    for(size_t len=2;len<=n;len<<=1) {
        double ang=(inverse?2:-2)*std::numbers::pi_v<double>/static_cast<double>(len);
        std::complex<double> wlen(std::cos(ang),std::sin(ang));
        for(size_t i=0;i<n;i+=len) {
            std::complex<double> w(1,0);
            for(size_t j=0;j<len/2;j++) {
                const auto u=x[i+j],v=x[i+j+len/2]*w;
                x[i+j]=u+v; x[i+j+len/2]=u-v; w*=wlen;
            }
        }
        if(len==n) break;
    }
    if(inverse) for(auto& v:x) v/=static_cast<double>(n);
}
}
