// GalSim supplies both 1D phase vectors. Form their outer product and
// multiply the spectrum in a single pass, without a dense phase table.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cstring>

namespace {
struct Buffer {
    Py_buffer view{};
    ~Buffer() { if (view.obj) PyBuffer_Release(&view); }

    bool load(PyObject* array, bool writable) {
        const int flags = PyBUF_FORMAT | PyBUF_C_CONTIGUOUS | (writable ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(array, &view, flags) < 0) return false;
        if (view.ndim != 2 || std::strcmp(view.format, "d") != 0 ||
            view.itemsize != sizeof(double) ||
            reinterpret_cast<std::uintptr_t>(view.buf) % alignof(double)) {
            PyErr_SetString(PyExc_ValueError, "Expected a contiguous aligned float64 matrix");
            return false;
        }
        return true;
    }
};

PyObject* apply(PyObject*, PyObject* args) {
    PyObject *image, *x, *y;
    if (!PyArg_ParseTuple(args, "OOO", &image, &x, &y)) return nullptr;
    Buffer pixels, horizontal, vertical;
    if (!pixels.load(image, true) || !horizontal.load(x, false) ||
        !vertical.load(y, false)) return nullptr;

    const Py_ssize_t rows = pixels.view.shape[0], width = pixels.view.shape[1];
    if (width % 2 || horizontal.view.shape[0] != 1 || horizontal.view.shape[1] != width ||
        vertical.view.shape[0] != rows || vertical.view.shape[1] != 2) {
        PyErr_SetString(PyExc_ValueError, "Incompatible interleaved complex phase dimensions");
        return nullptr;
    }
    auto* data = static_cast<double*>(pixels.view.buf);
    const auto* px = static_cast<const double*>(horizontal.view.buf);
    const auto* py = static_cast<const double*>(vertical.view.buf);
    for (Py_ssize_t j = 0; j < rows; ++j) {
        const double yr = py[2*j], yi = py[2*j+1];
        auto* row = data + j*width;
        for (Py_ssize_t k = 0; k < width; k += 2) {
            const double pr = px[k]*yr - px[k+1]*yi;
            const double pi = px[k]*yi + px[k+1]*yr;
            const double re = row[k], im = row[k+1];
            row[k]   = re*pr - im*pi;
            row[k+1] = re*pi + im*pr;
        }
    }
    Py_RETURN_NONE;
}

PyMethodDef methods[] = {
    {"apply", apply, METH_VARARGS, "Apply separable phases to a writable complex image."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_phase", nullptr, -1, methods};
}

PyMODINIT_FUNC PyInit__phase() { return PyModule_Create(&module); }
