#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "vortex/types.hpp"
#include "vortex/proximity_graph.hpp"
#include "vortex/vortex.hpp"
#include "vortex/flann_adapter.hpp"

#include <vector>
#include <memory>
#include <iostream>

using namespace vortex;

// Helper: parse Python 2D sequence to Dataset (std::vector<Point>)
static bool parse_dataset(PyObject* py_obj, Dataset& dataset) {
    if (!PySequence_Check(py_obj)) {
        PyErr_SetString(PyExc_TypeError, "Expected a list/sequence of points.");
        return false;
    }
    Py_ssize_t n = PySequence_Size(py_obj);
    dataset.resize(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* row = PySequence_GetItem(py_obj, i);
        if (!row || !PySequence_Check(row)) {
            Py_XDECREF(row);
            PyErr_SetString(PyExc_TypeError, "Each point must be a sequence of floats.");
            return false;
        }
        Py_ssize_t d = PySequence_Size(row);
        dataset[i].resize(d);
        for (Py_ssize_t j = 0; j < d; ++j) {
            PyObject* item = PySequence_GetItem(row, j);
            dataset[i][j] = static_cast<float>(PyFloat_AsDouble(item));
            Py_DECREF(item);
            if (PyErr_Occurred()) {
                Py_DECREF(row);
                return false;
            }
        }
        Py_DECREF(row);
    }
    return true;
}

// Helper: parse single point
static bool parse_point(PyObject* py_obj, Point& pt) {
    if (!PySequence_Check(py_obj)) {
        PyErr_SetString(PyExc_TypeError, "Expected a sequence of floats.");
        return false;
    }
    Py_ssize_t d = PySequence_Size(py_obj);
    pt.resize(d);
    for (Py_ssize_t j = 0; j < d; ++j) {
        PyObject* item = PySequence_GetItem(py_obj, j);
        pt[j] = static_cast<float>(PyFloat_AsDouble(item));
        Py_DECREF(item);
        if (PyErr_Occurred()) return false;
    }
    return true;
}

// Helper: convert predictions to Python list
static PyObject* make_py_list(const std::vector<int>& vec) {
    Py_ssize_t n = vec.size();
    PyObject* py_list = PyList_New(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyList_SET_ITEM(py_list, i, PyLong_FromLong(vec[i]));
    }
    return py_list;
}

// ============================================================================
// 1. VortexIndex Binding
// ============================================================================
struct VortexContainer {
    Dataset points;
    VortexIndex index;
};

static void vortex_destructor(PyObject* capsule) {
    auto* obj = static_cast<VortexContainer*>(PyCapsule_GetPointer(capsule, "vortex.Vortex"));
    delete obj;
}

static PyObject* py_vortex_create(PyObject* self, PyObject* args) {
    (void)self;
    (void)args;
    auto* container = new VortexContainer();
    return PyCapsule_New(container, "vortex.Vortex", vortex_destructor);
}

static PyObject* py_vortex_fit(PyObject* self, PyObject* args, PyObject* kwargs) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_points = nullptr;
    float epsilon = 0.1f;
    float r_max = 0.0f;
    int max_depth = 64;
    int k_pool = 64;
    int max_degree = 24;
    int min_degree = 0;
    int iters = 6;
    int enable_coalescing = 1;
    int enable_buckets = 1;
    int enable_variance_split = 1;

    static const char* kwlist[] = {
        "capsule", "points", "epsilon", "r_max",
        "max_depth", "k_pool", "max_degree", "min_degree", "iters",
        "enable_coalescing", "enable_buckets", "enable_variance_split", nullptr
    };

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|ffiiiiiiii", const_cast<char**>(kwlist),
                                     &capsule, &py_points, &epsilon, &r_max,
                                     &max_depth, &k_pool, &max_degree, &min_degree, &iters,
                                     &enable_coalescing, &enable_buckets, &enable_variance_split)) {
        return nullptr;
    }

    auto* container = static_cast<VortexContainer*>(PyCapsule_GetPointer(capsule, "vortex.Vortex"));
    if (!container) return nullptr;

    if (!parse_dataset(py_points, container->points)) return nullptr;

    VortexParams params;
    params.epsilon = epsilon;
    params.r_max = r_max;
    params.max_depth = static_cast<size_t>(max_depth);
    params.k_pool = static_cast<size_t>(k_pool);
    params.max_degree = static_cast<size_t>(max_degree);
    params.min_degree = static_cast<size_t>(min_degree);
    params.nndescent_iters = static_cast<size_t>(iters);
    params.enable_coalescing = (enable_coalescing != 0);
    params.enable_buckets = (enable_buckets != 0);
    params.enable_variance_split = (enable_variance_split != 0);

    Py_BEGIN_ALLOW_THREADS
    container->index.build(container->points, params);
    Py_END_ALLOW_THREADS

    const auto& s = container->index.get_stats();
    return Py_BuildValue("{s:d,s:d,s:d,s:d,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:d}",
                         "graph_build_time_ms", s.graph_build_time_ms,
                         "tree_build_time_ms", s.tree_build_time_ms,
                         "total_build_time_ms", s.total_build_time_ms,
                         "effective_r_max", static_cast<double>(s.effective_r_max),
                         "total_nodes", static_cast<unsigned long long>(s.total_nodes),
                         "leaf_nodes", static_cast<unsigned long long>(s.leaf_nodes),
                         "exact_leaves", static_cast<unsigned long long>(s.exact_leaves),
                         "approx_leaves", static_cast<unsigned long long>(s.approx_leaves),
                         "out_of_bounds_leaves", static_cast<unsigned long long>(s.out_of_bounds_leaves),
                         "coalesced_leaves", static_cast<unsigned long long>(s.coalesced_leaves),
                         "total_bucket_entries", static_cast<unsigned long long>(s.total_bucket_entries),
                         "max_depth", static_cast<unsigned long long>(s.max_depth),
                         "avg_leaf_depth", s.avg_leaf_depth);
}

static PyObject* py_vortex_query(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_q = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &capsule, &py_q)) return nullptr;

    auto* container = static_cast<VortexContainer*>(PyCapsule_GetPointer(capsule, "vortex.Vortex"));
    if (!container) return nullptr;

    Point q;
    if (!parse_point(py_q, q)) return nullptr;

    int idx = container->index.query(q);
    return PyLong_FromLong(idx);
}

static PyObject* py_vortex_predict(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_queries = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &capsule, &py_queries)) return nullptr;

    auto* container = static_cast<VortexContainer*>(PyCapsule_GetPointer(capsule, "vortex.Vortex"));
    if (!container) return nullptr;

    Dataset queries;
    if (!parse_dataset(py_queries, queries)) return nullptr;

    std::vector<int> preds(queries.size());
    Py_BEGIN_ALLOW_THREADS
    for (size_t i = 0; i < queries.size(); ++i) {
        preds[i] = container->index.query(queries[i]);
    }
    Py_END_ALLOW_THREADS

    return make_py_list(preds);
}

// ============================================================================
// 2. FlannKDTree Binding
// ============================================================================
struct FlannContainer {
    Dataset points;
    FlannKDTree tree;
};

static void flann_destructor(PyObject* capsule) {
    auto* obj = static_cast<FlannContainer*>(PyCapsule_GetPointer(capsule, "vortex.FlannKDTree"));
    delete obj;
}

static PyObject* py_flann_create(PyObject* self, PyObject* args) {
    (void)self;
    (void)args;
    auto* container = new FlannContainer();
    return PyCapsule_New(container, "vortex.FlannKDTree", flann_destructor);
}

static PyObject* py_flann_fit(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_points = nullptr;
    int num_trees = 1;

    if (!PyArg_ParseTuple(args, "OO|i", &capsule, &py_points, &num_trees)) return nullptr;
    auto* container = static_cast<FlannContainer*>(PyCapsule_GetPointer(capsule, "vortex.FlannKDTree"));
    if (!container) return nullptr;

    if (!parse_dataset(py_points, container->points)) return nullptr;

    Py_BEGIN_ALLOW_THREADS
    container->tree.build(container->points, num_trees);
    Py_END_ALLOW_THREADS

    return PyFloat_FromDouble(container->tree.get_build_time_ms());
}

static PyObject* py_flann_query(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_q = nullptr;
    int checks = 32;
    float eps = 0.0f;
    if (!PyArg_ParseTuple(args, "OO|if", &capsule, &py_q, &checks, &eps)) return nullptr;

    auto* container = static_cast<FlannContainer*>(PyCapsule_GetPointer(capsule, "vortex.FlannKDTree"));
    if (!container) return nullptr;

    Point q;
    if (!parse_point(py_q, q)) return nullptr;

    int idx = container->tree.query(q, checks, eps);
    return PyLong_FromLong(idx);
}

static PyObject* py_flann_predict(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_queries = nullptr;
    int checks = 32;
    float eps = 0.0f;
    if (!PyArg_ParseTuple(args, "OO|if", &capsule, &py_queries, &checks, &eps)) return nullptr;

    auto* container = static_cast<FlannContainer*>(PyCapsule_GetPointer(capsule, "vortex.FlannKDTree"));
    if (!container) return nullptr;

    Dataset queries;
    if (!parse_dataset(py_queries, queries)) return nullptr;

    std::vector<int> preds(queries.size());
    Py_BEGIN_ALLOW_THREADS
    for (size_t i = 0; i < queries.size(); ++i) {
        preds[i] = container->tree.query(queries[i], checks, eps);
    }
    Py_END_ALLOW_THREADS

    return make_py_list(preds);
}

// ============================================================================
// 3. FlannKMeansTree Binding
// ============================================================================
struct FlannKMeansContainer {
    Dataset points;
    FlannKMeansTree tree;
};

static void flann_kmeans_destructor(PyObject* capsule) {
    auto* obj = static_cast<FlannKMeansContainer*>(PyCapsule_GetPointer(capsule, "vortex.FlannKMeansTree"));
    delete obj;
}

static PyObject* py_flann_kmeans_create(PyObject* self, PyObject* args) {
    (void)self;
    (void)args;
    auto* container = new FlannKMeansContainer();
    return PyCapsule_New(container, "vortex.FlannKMeansTree", flann_kmeans_destructor);
}

static PyObject* py_flann_kmeans_fit(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_points = nullptr;
    int branching = 32;
    int iterations = 11;
    float cb_index = 0.2f;

    if (!PyArg_ParseTuple(args, "OO|iif", &capsule, &py_points, &branching, &iterations, &cb_index)) return nullptr;
    auto* container = static_cast<FlannKMeansContainer*>(PyCapsule_GetPointer(capsule, "vortex.FlannKMeansTree"));
    if (!container) return nullptr;

    if (!parse_dataset(py_points, container->points)) return nullptr;

    Py_BEGIN_ALLOW_THREADS
    container->tree.build(container->points, branching, iterations, cb_index);
    Py_END_ALLOW_THREADS

    return PyFloat_FromDouble(container->tree.get_build_time_ms());
}

static PyObject* py_flann_kmeans_query(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_q = nullptr;
    int checks = 32;
    float eps = 0.0f;
    if (!PyArg_ParseTuple(args, "OO|if", &capsule, &py_q, &checks, &eps)) return nullptr;

    auto* container = static_cast<FlannKMeansContainer*>(PyCapsule_GetPointer(capsule, "vortex.FlannKMeansTree"));
    if (!container) return nullptr;

    Point q;
    if (!parse_point(py_q, q)) return nullptr;

    int idx = container->tree.query(q, checks, eps);
    return PyLong_FromLong(idx);
}

static PyObject* py_flann_kmeans_predict(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_queries = nullptr;
    int checks = 32;
    float eps = 0.0f;
    if (!PyArg_ParseTuple(args, "OO|if", &capsule, &py_queries, &checks, &eps)) return nullptr;

    auto* container = static_cast<FlannKMeansContainer*>(PyCapsule_GetPointer(capsule, "vortex.FlannKMeansTree"));
    if (!container) return nullptr;

    Dataset queries;
    if (!parse_dataset(py_queries, queries)) return nullptr;

    std::vector<int> preds(queries.size());
    Py_BEGIN_ALLOW_THREADS
    for (size_t i = 0; i < queries.size(); ++i) {
        preds[i] = container->tree.query(queries[i], checks, eps);
    }
    Py_END_ALLOW_THREADS

    return make_py_list(preds);
}

// Method table
static PyMethodDef VortexMethods[] = {
    {"vortex_create", py_vortex_create, METH_NOARGS, "Create VortexIndex instance"},
    {"vortex_fit", reinterpret_cast<PyCFunction>(py_vortex_fit), METH_VARARGS | METH_KEYWORDS, "Build VortexIndex on dataset"},
    {"vortex_query", py_vortex_query, METH_VARARGS, "Query single point in VortexIndex"},
    {"vortex_predict", py_vortex_predict, METH_VARARGS, "Query batch of points in VortexIndex"},

    {"flann_create", py_flann_create, METH_NOARGS, "Create FlannKDTree instance"},
    {"flann_fit", py_flann_fit, METH_VARARGS, "Build FlannKDTree on dataset"},
    {"flann_query", py_flann_query, METH_VARARGS, "Query single point in FlannKDTree"},
    {"flann_predict", py_flann_predict, METH_VARARGS, "Query batch of points in FlannKDTree"},

    {"flann_kmeans_create", py_flann_kmeans_create, METH_NOARGS, "Create FlannKMeansTree instance"},
    {"flann_kmeans_fit", py_flann_kmeans_fit, METH_VARARGS, "Build FlannKMeansTree on dataset"},
    {"flann_kmeans_query", py_flann_kmeans_query, METH_VARARGS, "Query single point in FlannKMeansTree"},
    {"flann_kmeans_predict", py_flann_kmeans_predict, METH_VARARGS, "Query batch of points in FlannKMeansTree"},

    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef vortexmodule = {
    PyModuleDef_HEAD_INIT,
    "_vortex",
    "Native C++ implementation of VORTEX (Voronoi Tree Index) and FLANN KD-Tree",
    -1,
    VortexMethods,
    nullptr, nullptr, nullptr, nullptr
};

PyMODINIT_FUNC PyInit__vortex(void) {
    return PyModule_Create(&vortexmodule);
}
