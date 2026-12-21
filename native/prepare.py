"""Prepare pinned inputs for the optional extension without modifying GalSim."""
from hashlib import sha256
from pathlib import Path
import tarfile
import zipfile

GALSIM = "galsim-2.8.5.tar.gz"
PYBIND = "pybind11-3.0.1-py3-none-any.whl"
DIGESTS = {
    GALSIM: "e449bb0d30ece16c3ee7345846b01f0c54e482e37755b623c17174881cfe5ad3",
    PYBIND: "aa8f0aa6e0a94d3b64adfc38f560f33f15e589be2175e103c0a33c6bce55ee89",
}


def prepare(archives, destination):
    archives, out = Path(archives), Path(destination)
    for filename, digest in DIGESTS.items():
        if sha256((archives / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {filename}")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archives / PYBIND) as wheel:
        for name in wheel.namelist():
            if name.startswith("pybind11/include/") and name.endswith(".h"):
                wheel.extract(name, out)

    with tarfile.open(archives / GALSIM) as source:
        root = "galsim-2.8.5/src/"
        hankel = source.extractfile(root + "math/Hankel.cpp").read().decode()
        sersic = source.extractfile(root + "SBSersic.cpp").read().decode()
        table = source.extractfile(root + "Table.cpp").read().decode()
        header = source.extractfile("galsim-2.8.5/include/galsim/SBSersicImpl.h").read().decode()

    # Use the upstream natural-spline solver and interpolation expression
    # verbatim, in a private class with no virtual calls on the hot path.
    begin = table.index("        double _interp(", table.index("    class TSpline :"))
    end = table.index("        double integ_step(", begin)
    solver = table.index("    void TSpline::setupSpline()")
    finish = table.index("    class TGSInterpolant", solver)
    notice = table[:table.index("*/") + 2]
    methods = table[begin:end] + table[solver:finish].replace("TSpline::", "")
    (out / "spline.inc").write_text(notice + "\n" + methods)
    header = header.replace("        double kValue(double ksq) const;",
        "        double kValue(double ksq) const;\n        double slope(double t) const;")
    header = header.replace("        ~SBSersicImpl() {}",
        "        ~SBSersicImpl() {}\n        const SersicInfo& info() const { return *_info; }")
    (out / "ChroSersicImpl.h").write_text(header.replace("mutable TableBuilder _ft",
                                                       "mutable ChroSpline _ft"))
    sersic = sersic.replace('"SBSersicImpl.h"', '"ChroSersicImpl.h"')

    # Only the two Ogata integrator classes are needed for positive k.
    # Keep the original includes, namespaces and copyright notice.
    hankel = (hankel[:hankel.index("    // Integrand class")]
              + hankel[hankel.index("    class HankelIntegrator"):hankel.index("    double hankel_inf(")]
              + "}\n}\n")
    # Keep the adaptive algorithm intact and specialize both inner calls
    # for the untruncated Sersic radial function.
    hankel = hankel.replace("double integrate(const std::function<double(double)> f,",
                            "template<class F> double integrate(const F& f,")
    sersic = sersic.replace("class SersicRadialFunction:", "class SersicRadialFunction final:")
    (out / "Hankel.inc").write_text(hankel)
    # Only untruncated profiles reach this private class. Preserve the
    # upstream table construction and replace its single quadrature call.
    loop = sersic.index("        for (double logk = std::log(kmin)")
    start = sersic.index("            double val;", loop)
    end = sersic.index("            val /= hankel_norm;", start)
    sersic = (sersic[:loop] + "        Integrals integrals;\n" + sersic[loop:start]
              + "            double val = integrals.take(logk, dlogk, I,\n"
              + "                _gsparams->integration_relerr,\n"
              + "                _gsparams->integration_abserr*hankel_norm);\n"
              + sersic[end:])
    # Split the oblique Fourier grid without changing its coordinate sums.
    start = sersic.index("        for (int j=0; j<n; ++j,kx0+=dkxy,ky0+=dky,ptr+=skip)")
    sersic = sersic[:start] + '        #include "fill_rows.inc"\n' + sersic[start:]
    (out / "SBSersic.inc").write_text(sersic)
    return [str(out), str(out / "pybind11/include")]
