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
#define hankel_inf chro_hankel_inf
#define hankel_trunc chro_hankel_trunc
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

public:
    template <class Radial>
    double take(double logk, double step, const Radial& radial, double rel, double abs) {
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
                        s.value = galsim::math::hankel_inf(radial, s.k, 0., rel, abs);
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

#include "SBSersic.inc"

PYBIND11_MODULE(_sersic_tables, module) {
    // Return the existing SBProfile binding. Its shared implementation keeps
    // our independent table alive without changing GalSim's Python classes.
    module.def("profile", [](double n, double scale, double flux,
                             const galsim::GSParams& params, unsigned threads) {
        if (threads < 2 || threads > 32 || !(n >= 3.5 && n <= 6.2))
            throw std::invalid_argument("Unsupported Sersic table request");
        // An exception in upstream buildFT may leave a partial cache entry.
        // Never hand that entry to another scene in the same interpreter.
        static bool failed = false;
        if (failed) throw std::runtime_error("Sersic table backend unavailable");
        table_threads = threads;
        galsim::SBProfile profile = galsim::ChroSersic(n, scale, flux, 0., params);
        // Finish building before publishing the profile. A failed request
        // can still be handled by the original GalSim object.
        try {
            profile.maxK();
        } catch (...) {
            failed = true;
            throw;
        }
        return profile;
    });
}
