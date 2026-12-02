#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace m321 {
struct Headroom { double peak, gain; };
/**
 * @brief Apply headroom.
 * @param samples Audio sample buffer.
 * @return Result of apply headroom.
 */
inline Headroom apply_headroom(std::vector<float>& samples) {
 double peak=0.;
 for(float x:samples){if(!std::isfinite(x)) throw std::invalid_argument("nonfinite accumulated audio");peak=std::max(peak,std::abs(double(x)));}
 const double gain=peak>1.0?0.966/peak:1.0;
 if(gain<1.) for(float& x:samples)x=static_cast<float>(double(x)*gain);
 return {peak,gain};
}
}
