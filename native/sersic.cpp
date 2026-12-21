// Optional macOS backend for the matching GalSim 2.8.5 wheel.
// The generated includes retain GalSim's copyright and are built from the
// verified upstream distribution. See src/chromorph/SERSIC_LICENSES.txt.
#include <pybind11/pybind11.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <exception>

// Keep the new class, its cache and the thread-local quadrature state separate
// from the classes in the loaded GalSim bundle.
#define SBSersic ChroSersic
#define SersicInfo ChroSersicInfo
#define SersicIntegratedFlux ChroSersicIntegratedFlux
#define SersicTruncatedScale ChroSersicTruncatedScale
#define SersicHLR ChroSersicHLR
#define HankelIntegrator ChroHankelIntegrator
#define AdaptiveHankelIntegrator ChroAdaptiveHankelIntegrator
#include "Hankel.inc"
#include "fmath/fmath.hpp"

namespace {
thread_local unsigned table_threads = 1;

// Only the independent radial integrals run concurrently. GalSim still owns
// the ascending log-k loop, stopping rule, spline and high-k extrapolation.
class Integrals {
    struct Sample {
        double k, value;
        std::exception_ptr error;
    };
    std::array<Sample, 32> samples;
    unsigned next = 0, count = 0;

    template <class Radial>
    static double integrate(const Radial& radial, double k, double rel, double abs) {
        // These samples always have k = exp(logk) > 0 and Bessel order zero.
        // The adaptive integrator grows its own node and weight buffers.
        static thread_local galsim::math::AdaptiveHankelIntegrator integral(0.);
        return integral.integrate(radial, k, rel, abs);
    }

public:
    template <class Radial>
    double take(double logk, double step, const Radial& radial, double rel, double abs) {
        // A single-threaded index helper needs neither dispatch nor lookahead.
        if (table_threads == 1) return integrate(radial, fmath::expd(logk), rel, abs);
        if (next == count) {
            count = next = 0;
            // Match the reference's repeated additions, including rounding.
            for (; count < samples.size() && logk < std::log(500.); logk += step)
                samples[count++] = {fmath::expd(logk), 0., nullptr};

            const unsigned lanes = std::min(count, table_threads);
            // The high-frequency end usually costs more. Claim that work
            // first and let faster cores pick up extra samples.
            std::atomic<unsigned> cursor{0};
            auto compute = [&](size_t) {
                for (;;) {
                    const unsigned i = cursor.fetch_add(1, std::memory_order_relaxed);
                    if (i >= count) break;
                    auto& s = samples[count - 1 - i];
                    try {
                        s.value = integrate(radial, s.k, rel, abs);
                    } catch (...) {
                        // The serial loop may stop before needing this sample.
                        s.error = std::current_exception();
                    }
                }
            };
            dispatch_apply_f(lanes, DISPATCH_APPLY_AUTO, &compute,
                [](void* context, size_t i) { (*static_cast<decltype(compute)*>(context))(i); });
        }
        auto& s = samples[next++];
        if (s.error) std::rethrow_exception(s.error);
        return s.value;
    }
};
}

#include "Table.h"
namespace galsim {
// The log-frequency nodes are equally spaced to the same tolerance as
// GalSim's ArgVec. Keep the original divisions, ceil and endpoint clamps.
class ChroSpline {
    std::vector<double> _args, _vals, _y2;
    int _n = 0;
    double step = 0.;
    #include "spline.inc"
public:
    explicit ChroSpline(Table::interpolant method) {
        if (method != Table::spline) throw std::invalid_argument("Expected spline");
    }

    void addEntry(double x, double y) {
        _args.push_back(x);
        _vals.push_back(y);
    }

    double argMax() const { return _args.back(); }
    bool finalized() const { return _n != 0; }

    void finalize() {
        _n = static_cast<int>(_args.size());
        if (_n < 2) throw std::runtime_error("Insufficient spline nodes");
        step = (_args.back() - _args.front()) / (_n - 1);
        for (int i = 1; i < _n; ++i)
            if (!(std::abs((_args[i] - _args.front()) / step - i) <= 0.01))
                throw std::runtime_error("Irregular spline nodes");
        setupSpline();
    }

    double derivative(double x) const {
        if (!(x >= _args.front() && x <= _args.back())) return 0.;
        const int i = std::max(1, std::min(_n-1, int(std::ceil((x-_args.front())/step))));
        const double h = _args[i] - _args[i-1];
        const double a = (_args[i]-x)/h, b = 1.-a;
        return (_vals[i]-_vals[i-1])/h +
            h*((1.-3.*a*a)*_y2[i-1]+(3.*b*b-1.)*_y2[i])/6.;
    }

    double operator()(double x) const {
        if (!(x >= _args.front() && x <= _args.back())) return 0.;
        const int i = static_cast<int>(std::ceil((x - _args.front()) / step));
        return _interp(x, std::max(1, std::min(i, _n - 1)));
    }
};
}

#include "SBSersic.inc"

#include <pybind11/numpy.h>
namespace py = pybind11;

namespace galsim {
// dF/dt for t = squared radial frequency in scale-radius units.
double ChroSersicInfo::slope(double t) const {
    if (t >= _ksq_max) return -(_highk_a + 1.5*_highk_b/std::sqrt(t))/(t*t);
    if (t < _ksq_min) return _kderiv2 + 2.*t*_kderiv4;
    const double x = .5*std::log(t);
    return (.5*_ft.derivative(x)-_ft(x))/(t*t);
}
struct ShapeProfile : ChroSersic {
    using ChroSersic::ChroSersic;
    const ChroSersicInfo& info() const {
        return static_cast<const SBSersicImpl&>(*_pimpl).info();
    }
};
}

// Both entry points share the same private table cache. An interrupted
// buildFT may leave a partial entry, so disable both on failure.
static bool failed = false;
static void finalize_profile(const galsim::SBProfile& profile) {
    try {
        profile.maxK();
    } catch (...) {
        failed = true;
        throw;
    }
}

PYBIND11_MODULE(_sersic_tables, module) {
    module.attr("minimum_profile_n") = .3;
    module.def("shape", [](double n, double radius, double re, double q, double pa,
        const galsim::GSParams& params, py::array_t<double, py::array::c_style> matrix,
        double dk, int ymin, py::array_t<std::complex<double>, py::array::c_style> kernel) {
        if (!(n>=.3 && n<=6.2 && q>0 && q<=1 && radius>0 && re>0 && dk>0 &&
              params.table_spacing>=1. && params.kvalue_accuracy>0.) ||
              matrix.ndim()!=2 || matrix.shape(0)!=2 || matrix.shape(1)!=2 || kernel.ndim()!=2)
            throw std::invalid_argument("Invalid Sersic derivative grid");
        if (failed) throw std::runtime_error("Sersic table backend unavailable");
        galsim::ShapeProfile profile(n,radius,1.,0.,params);
        finalize_profile(profile);
        const auto& info = profile.info();
        const auto k=kernel.unchecked<2>();
        py::array_t<std::complex<double>> result({py::ssize_t(3),k.shape(0),k.shape(1)});
        auto out = result.mutable_unchecked<3>();
        const double rad = M_PI/180., s=std::sin(pa*rad), c=std::cos(pa*rad);
        const auto m=matrix.unchecked<2>();
        // Pull detector frequencies back through the observation matrix,
        // then rotate to the principal axes. GalSim's circularized radius
        // includes sqrt(q), so radius/sqrt(q) is independent of q at fixed re.
        const double f=dk*radius/std::sqrt(q);
        const double ux=f*(m(0,0)*c+m(0,1)*s), uy=f*(m(1,0)*c+m(1,1)*s);
        const double vx=f*(m(0,1)*c-m(0,0)*s), vy=f*(m(1,1)*c-m(1,0)*s);
        for (py::ssize_t j=0;j<k.shape(0);++j) {
            const double y = double(j)+ymin;
            for (py::ssize_t i=0;i<k.shape(1);++i) {
                const double u=ux*i+uy*y, v=vx*i+vy*y, t=u*u+q*q*v*v;
                const auto d = k(j,i)*(2.*info.slope(t));
                out(0,j,i)=d*(t/re);
                out(1,j,i)=d*(q*v*v);
                out(2,j,i)=d*((1.-q*q)*u*v*rad);
            }
        }
        return result;
    });
    // Return the existing SBProfile binding. Its shared implementation keeps
    // our independent table alive without changing GalSim's Python classes.
    module.def("profile", [](double n, double scale, double flux,
                             const galsim::GSParams& params, unsigned threads) {
        if (threads < 1 || threads > 32 || !(n >= .3 && n <= 6.2) ||
            !(params.table_spacing > 0.) || !(params.kvalue_accuracy > 0.))
            throw std::invalid_argument("Unsupported Sersic table request");
        if (failed) throw std::runtime_error("Sersic table backend unavailable");
        table_threads = threads;
        galsim::SBProfile profile = galsim::ChroSersic(n, scale, flux, 0., params);
        finalize_profile(profile);
        return profile;
    });
}
