// GalSim 2.8.5 uses a read-only index calculation for uniformly spaced
// log-k spline nodes. Other spacings can use a mutable lookup cursor.
// maxK() has already finalized this untruncated profile's table.
if (table_threads > 1 && n >= 1024 && m >= 512 && gsparams.table_spacing == 1. &&
    gsparams.kvalue_accuracy == 1.e-5) {
    std::array<std::exception_ptr, 2> errors{};
    auto fill = [&](size_t lane) {
        try {
            const int first = lane ? n/2 : 0;
            const int last = lane ? n : n/2;
            // Replay the additions in order. A direct product changes rounding.
            double x = kx0, y = ky0;
            for (int j=0; j<first; ++j) { x += dkxy; y += dky; }
            for (int j=first; j<last; ++j, x+=dkxy, y+=dky) {
                auto* row = ptr + std::ptrdiff_t(j) * (m + skip);
                double kx = x, ky = y;
                for (int i=0; i<m; ++i, kx+=dkx, ky+=dkyx)
                    row[i] = _flux * _info->kValue(kx*kx + ky*ky);
            }
        } catch (...) {
            errors[lane] = std::current_exception();
        }
    };
    dispatch_apply_f(2, DISPATCH_APPLY_AUTO, &fill,
        [](void* context, size_t lane) { (*static_cast<decltype(fill)*>(context))(lane); });
    for (auto& error : errors)
        if (error) std::rethrow_exception(error);
    return;
}
