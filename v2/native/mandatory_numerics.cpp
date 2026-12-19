// Optional allocation-free hot loops. OpenCV masks and final NumPy fits stay
// in their original implementations; this library has no OpenCV dependency.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

API int aim_mandatory_abi() { return 1; }

// out has capacity ceil(width/8) rows of x, top_y, bottom_y.
API int aim_strip_columns(const uint8_t* mask, int height, int width,
                          int64_t stride, int ox, int oy, double* out) {
    if (!mask || !out || height <= 0 || width <= 0 || stride < width) return -1;
    int used = 0;
    for (int col = 0; col < width; col += 8) {
        int count = 0, first = -1, last = -1;
        for (int row = 0; row < height; ++row) {
            if (mask[row * stride + col]) {
                if (first < 0) first = row;
                last = row; ++count;
            }
        }
        if (count < 20) continue;
        int span = last - first + 1;
        if (first <= 2 || last >= height - 3 || span < 30 || double(count) / span < .6) continue;
        out[3 * used] = ox + col;
        out[3 * used + 1] = oy + first;
        out[3 * used + 2] = oy + last;
        ++used;
    }
    return used;
}

// u and span are prepared with NumPy, preserving centering and proposal order.
// Threshold-near trials are marked for original np.polyfit recomputation.
API int aim_edge_proposals(const double* points, const double* u, int n,
                           const int32_t* indices, int trials, double span,
                           uint8_t* valid, uint8_t* uncertain, uint8_t* masks) {
    if (!points || !u || !indices || !valid || !uncertain || !masks || n < 3 || trials < 1 || !(span > 0)) return -1;
    for (int t = 0; t < trials; ++t) {
        int i = indices[3*t], j = indices[3*t+1], k = indices[3*t+2];
        if (i < 0 || j < 0 || k < 0 || i >= n || j >= n || k >= n || i == j || i == k || j == k) return -1;
        double x0 = points[2*i], x1 = points[2*j], x2 = points[2*k];
        bool enough_span = std::max({x0,x1,x2}) - std::min({x0,x1,x2}) >= .4*span;
        double d01 = (points[2*j+1] - points[2*i+1]) / (u[j]-u[i]);
        double d12 = (points[2*k+1] - points[2*j+1]) / (u[k]-u[j]);
        double a = (d12-d01)/(u[k]-u[i]);
        double b = d01-a*(u[j]+u[i]);
        double c = points[2*i+1]-a*(u[i]*u[i])-b*u[i];
        double s0 = (2*a*u[0]+b)/span, s1 = (2*a*u[n-1]+b)/span;
        valid[t] = enough_span && std::max(std::abs(s0),std::abs(s1)) <= .3;
        bool near = std::min(std::abs(std::abs(s0)-.3),std::abs(std::abs(s1)-.3)) < 1e-10;
        for (int q = 0; q < n; ++q) {
            double residual = std::abs(points[2*q+1]-(a*(u[q]*u[q])+b*u[q]+c));
            masks[t*n+q] = residual <= 2;
            near = near || std::abs(residual-2) < 1e-7;
        }
        uncertain[t] = near && enough_span;
    }
    return 0;
}

// curves = [top a,b,c, bottom a,b,c]; bounds = [lo,hi]; intervals optional.
// code 0: valid; 1: unavailable; 2: numerically delicate, use baseline roots.
API int aim_local_width(const double* curves, const double* bounds,
                        const double* intervals, int count, int restricted,
                        double x, double y, double* result) {
    if (!curves || !bounds || !result || count < 0 || (count && !intervals)) return -1;
    auto supported = [&](double xx) {
        if (!(bounds[0] <= xx && xx <= bounds[1])) return false;
        if (!restricted) return true;
        for (int i=0; i<count; ++i) if (intervals[2*i] <= xx && xx <= intervals[2*i+1]) return true;
        return false;
    };
    if (!std::isfinite(x) || !std::isfinite(y) || !supported(x)) return 1;
    double slope = ((2*curves[0]*x+curves[1]) + (2*curves[3]*x+curves[4]))/2;
    double norm = std::sqrt(slope*slope+1), nx = -slope/norm, ny = 1/norm, distances[2];
    for (int i=0; i<2; ++i) {
        double a=curves[3*i], b=curves[3*i+1], c=curves[3*i+2];
        double A=a*nx*nx, B=2*a*x*nx+b*nx-ny, C=a*x*x+b*x+c-y, d;
        if (A==0) {
            if (B==0) return 2;
            d=-C/B;
        } else {
            double discriminant=B*B-4*A*C;
            if (discriminant <= 1e-12*(B*B+std::abs(4*A*C))) return 2;
            double root=std::sqrt(discriminant);
            double q=-.5*(B+std::copysign(root,B));
            if (q==0) return 2;
            double d0=q/A, d1=C/q;
            // np.roots returns the larger-magnitude root first in this regime.
            d=std::abs(d0)<=std::abs(d1) ? d0 : d1;
        }
        double ix=x+d*nx;
        // Preserve baseline decisions at support endpoints despite root rounding.
        if (std::abs(ix-bounds[0])<1e-9 || std::abs(ix-bounds[1])<1e-9) return 2;
        for (int j=0; restricted && j<count; ++j)
            if (std::abs(ix-intervals[2*j])<1e-9 || std::abs(ix-intervals[2*j+1])<1e-9) return 2;
        if (!supported(ix)) return 1;
        distances[i]=d;
    }
    if (distances[0]*distances[1]>0) return 1;
    double width=std::abs(distances[1]-distances[0]);
    if (!(width>0) || !std::isfinite(width)) return 1;
    *result=width; return 0;
}
