// C ABI for the reference implementation, with caller-owned, interleaved float32 xyz.
#include "vc/core/util/InpaintSurface.hpp"
#include <opencv2/core/utility.hpp>
#include <limits>

extern "C" int vc_fill(float *data, int rows, int cols, double unit, int max_iters) {
    if (!data || rows < 1 || cols < 1 || max_iters < 1) return -1;
    try {
        cv::Mat_<cv::Vec3f> view(rows, cols, reinterpret_cast<cv::Vec3f*>(data));
        return vc::core::util::inpaintSurfaceHoles(view,unit,max_iters);
    } catch (...) {
        return -2;
    }
}
