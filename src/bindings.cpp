#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "vortex/types.hpp"
#include "vortex/proximity_graph.hpp"
#include "vortex/vortex.hpp"
#include "vortex/flann_adapter.hpp"
#include "vortex/hcnng_adapter.hpp"

#include <vector>
#include <memory>
#include <iostream>
#include <cstring>
#include <chrono>
#include <random>

using namespace vortex;

// ============================================================================
// Parsing & Conversion Helpers (with zero-overhead NumPy Py_buffer fast path)
// ============================================================================

static bool parse_dataset(PyObject* py_obj, Dataset& dataset) {
    if (PyObject_CheckBuffer(py_obj)) {
        Py_buffer view;
        if (PyObject_GetBuffer(py_obj, &view, PyBUF_RECORDS_RO) == 0) {
            if (view.ndim == 2 && view.format && (view.format[0] == 'f' || view.format[0] == 'd')) {
                const Py_ssize_t n = view.shape[0];
                const Py_ssize_t d = view.shape[1];
                const char* base = static_cast<const char*>(view.buf);
                const Py_ssize_t stride0 = view.strides[0];
                const Py_ssize_t stride1 = view.strides[1];
                dataset.resize(n);
                if (view.format[0] == 'f' && stride1 == static_cast<Py_ssize_t>(sizeof(float))) {
                    for (Py_ssize_t i = 0; i < n; ++i) {
                        dataset[i].resize(d);
                        if (d > 0) {
                            std::memcpy(dataset[i].data(), base + i * stride0, static_cast<size_t>(d) * sizeof(float));
                        }
                    }
                } else if (view.format[0] == 'f') {
                    for (Py_ssize_t i = 0; i < n; ++i) {
                        dataset[i].resize(d);
                        const char* row = base + i * stride0;
                        for (Py_ssize_t j = 0; j < d; ++j) {
                            float val = 0.0f;
                            std::memcpy(&val, row + j * stride1, sizeof(float));
                            dataset[i][j] = val;
                        }
                    }
                } else {
                    for (Py_ssize_t i = 0; i < n; ++i) {
                        dataset[i].resize(d);
                        const char* row = base + i * stride0;
                        for (Py_ssize_t j = 0; j < d; ++j) {
                            double val = 0.0;
                            std::memcpy(&val, row + j * stride1, sizeof(double));
                            dataset[i][j] = static_cast<float>(val);
                        }
                    }
                }
                PyBuffer_Release(&view);
                return true;
            }
            PyBuffer_Release(&view);
        } else {
            PyErr_Clear();
        }
    }

    if (!PySequence_Check(py_obj)) {
        PyErr_SetString(PyExc_TypeError, "Expected a 2D array or sequence of points.");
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

static bool parse_point(PyObject* py_obj, Point& pt) {
    if (PyObject_CheckBuffer(py_obj)) {
        Py_buffer view;
        if (PyObject_GetBuffer(py_obj, &view, PyBUF_RECORDS_RO) == 0) {
            if (view.ndim == 1 && view.format && (view.format[0] == 'f' || view.format[0] == 'd')) {
                const Py_ssize_t d = view.shape[0];
                const char* base = static_cast<const char*>(view.buf);
                const Py_ssize_t stride0 = view.strides[0];
                pt.resize(d);
                if (view.format[0] == 'f' && stride0 == static_cast<Py_ssize_t>(sizeof(float))) {
                    if (d > 0) std::memcpy(pt.data(), base, static_cast<size_t>(d) * sizeof(float));
                } else if (view.format[0] == 'f') {
                    for (Py_ssize_t j = 0; j < d; ++j) {
                        float val = 0.0f;
                        std::memcpy(&val, base + j * stride0, sizeof(float));
                        pt[j] = val;
                    }
                } else {
                    for (Py_ssize_t j = 0; j < d; ++j) {
                        double val = 0.0;
                        std::memcpy(&val, base + j * stride0, sizeof(double));
                        pt[j] = static_cast<float>(val);
                    }
                }
                PyBuffer_Release(&view);
                return true;
            }
            PyBuffer_Release(&view);
        } else {
            PyErr_Clear();
        }
    }

    if (!PySequence_Check(py_obj)) {
        PyErr_SetString(PyExc_TypeError, "Expected a 1D array or sequence of floats.");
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

static PyObject* make_py_list(const std::vector<int>& vec) {
    Py_ssize_t n = vec.size();
    PyObject* py_list = PyList_New(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyList_SET_ITEM(py_list, i, PyLong_FromLong(vec[i]));
    }
    return py_list;
}

static PyObject* make_py_2d_list(const std::vector<std::vector<int>>& vecs) {
    Py_ssize_t n = vecs.size();
    PyObject* outer = PyList_New(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyList_SET_ITEM(outer, i, make_py_list(vecs[i]));
    }
    return outer;
}

// ============================================================================
// 0. SharedDataset Capsule (avoids duplicating multi-GB datasets in C++ RAM)
// ============================================================================
struct SharedDatasetContainer {
    std::shared_ptr<Dataset> points;
};

static void shared_dataset_destructor(PyObject* capsule) {
    auto* obj = static_cast<SharedDatasetContainer*>(PyCapsule_GetPointer(capsule, "vortex.SharedDataset"));
    delete obj;
}

static PyObject* py_dataset_create(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* py_points = nullptr;
    if (!PyArg_ParseTuple(args, "O", &py_points)) return nullptr;

    auto* container = new SharedDatasetContainer();
    container->points = std::make_shared<Dataset>();
    if (!parse_dataset(py_points, *container->points)) {
        delete container;
        return nullptr;
    }
    return PyCapsule_New(container, "vortex.SharedDataset", shared_dataset_destructor);
}

static std::shared_ptr<const Dataset> resolve_dataset(PyObject* py_obj) {
    if (PyCapsule_IsValid(py_obj, "vortex.SharedDataset")) {
        auto* shared = static_cast<SharedDatasetContainer*>(PyCapsule_GetPointer(py_obj, "vortex.SharedDataset"));
        return shared->points;
    }
    auto ds = std::make_shared<Dataset>();
    if (!parse_dataset(py_obj, *ds)) {
        return nullptr;
    }
    return ds;
}

// Forward declarations for cross-capsule calls
struct HcnngContainer {
    std::shared_ptr<const Dataset> points;
    HcnngIndex index;
};

static PyObject* build_vortex_stats_dict(const VortexStats& s) {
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

// ============================================================================
// 1. VortexIndex Binding
// ============================================================================
struct VortexContainer {
    std::shared_ptr<const Dataset> points;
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
    int enable_anchor_pstar = 1;

    static const char* kwlist[] = {
        "capsule", "points", "epsilon", "r_max",
        "max_depth", "k_pool", "max_degree", "min_degree", "iters",
        "enable_coalescing", "enable_buckets", "enable_variance_split", "enable_anchor_pstar", nullptr
    };

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|ffiiiiiiiii", const_cast<char**>(kwlist),
                                     &capsule, &py_points, &epsilon, &r_max,
                                     &max_depth, &k_pool, &max_degree, &min_degree, &iters,
                                     &enable_coalescing, &enable_buckets, &enable_variance_split,
                                     &enable_anchor_pstar)) {
        return nullptr;
    }

    auto* container = static_cast<VortexContainer*>(PyCapsule_GetPointer(capsule, "vortex.Vortex"));
    if (!container) return nullptr;

    auto ds = resolve_dataset(py_points);
    if (!ds) return nullptr;
    container->points = std::move(ds);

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
    params.enable_anchor_pstar = (enable_anchor_pstar != 0);

    Py_BEGIN_ALLOW_THREADS
    container->index.build(*container->points, params);
    Py_END_ALLOW_THREADS

    return build_vortex_stats_dict(container->index.get_stats());
}

static PyObject* py_vortex_fit_from_hcnng(PyObject* self, PyObject* args, PyObject* kwargs) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_points = nullptr;
    PyObject* hcnng_capsule = nullptr;
    float epsilon = 0.1f;
    float r_max = 0.0f;
    int max_depth = 64;
    int enable_coalescing = 1;
    int enable_buckets = 1;
    int enable_variance_split = 1;
    int enable_anchor_pstar = 1;

    static const char* kwlist[] = {
        "capsule", "points", "hcnng", "epsilon", "r_max",
        "max_depth", "enable_coalescing", "enable_buckets", "enable_variance_split",
        "enable_anchor_pstar", nullptr
    };

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO|ffiiiii", const_cast<char**>(kwlist),
                                     &capsule, &py_points, &hcnng_capsule, &epsilon, &r_max,
                                     &max_depth, &enable_coalescing, &enable_buckets, &enable_variance_split,
                                     &enable_anchor_pstar)) {
        return nullptr;
    }

    auto* container = static_cast<VortexContainer*>(PyCapsule_GetPointer(capsule, "vortex.Vortex"));
    auto* hcnng = static_cast<HcnngContainer*>(PyCapsule_GetPointer(hcnng_capsule, "vortex.HcnngGraph"));
    if (!container || !hcnng) return nullptr;

    auto ds = resolve_dataset(py_points);
    if (!ds) return nullptr;
    container->points = std::move(ds);

    VortexParams params;
    params.epsilon = epsilon;
    params.r_max = r_max;
    params.max_depth = static_cast<size_t>(max_depth);
    params.enable_coalescing = (enable_coalescing != 0);
    params.enable_buckets = (enable_buckets != 0);
    params.enable_variance_split = (enable_variance_split != 0);
    params.enable_anchor_pstar = (enable_anchor_pstar != 0);

    Py_BEGIN_ALLOW_THREADS
    container->index.build_from_graph(*container->points, hcnng->index.get_adj(), params);
    Py_END_ALLOW_THREADS

    return build_vortex_stats_dict(container->index.get_stats());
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
    std::shared_ptr<const Dataset> points;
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

    auto ds = resolve_dataset(py_points);
    if (!ds) return nullptr;
    container->points = std::move(ds);

    Py_BEGIN_ALLOW_THREADS
    container->tree.build(*container->points, num_trees);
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
    std::shared_ptr<const Dataset> points;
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

    auto ds = resolve_dataset(py_points);
    if (!ds) return nullptr;
    container->points = std::move(ds);

    Py_BEGIN_ALLOW_THREADS
    container->tree.build(*container->points, branching, iterations, cb_index);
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

// ============================================================================
// 4. HCNNG Graph & Fused Seed-Selection Search Bindings
// ============================================================================
static void hcnng_destructor(PyObject* capsule) {
    auto* obj = static_cast<HcnngContainer*>(PyCapsule_GetPointer(capsule, "vortex.HcnngGraph"));
    delete obj;
}

static PyObject* py_hcnng_create(PyObject* self, PyObject* args) {
    (void)self;
    (void)args;
    auto* container = new HcnngContainer();
    return PyCapsule_New(container, "vortex.HcnngGraph", hcnng_destructor);
}

static PyObject* build_hcnng_stats_dict(const HcnngStats& s) {
    return Py_BuildValue("{s:K,s:K,s:K,s:K,s:K,s:d,s:d,s:d}",
                         "num_points", static_cast<unsigned long long>(s.num_points),
                         "dim", static_cast<unsigned long long>(s.dim),
                         "num_edges", static_cast<unsigned long long>(s.num_edges),
                         "max_degree", static_cast<unsigned long long>(s.max_degree),
                         "min_degree", static_cast<unsigned long long>(s.min_degree),
                         "avg_degree", s.avg_degree,
                         "std_degree", s.std_degree,
                         "build_time_ms", s.build_time_ms);
}

static PyObject* py_hcnng_fit(PyObject* self, PyObject* args, PyObject* kwargs) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_points = nullptr;
    int min_cluster_size = 1000;
    int num_trees = 20;
    int max_mst_degree = 3;
    unsigned int seed = 42;

    static const char* kwlist[] = {
        "capsule", "points", "min_cluster_size", "num_trees", "max_mst_degree", "seed", nullptr
    };

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|iiiI", const_cast<char**>(kwlist),
                                     &capsule, &py_points, &min_cluster_size, &num_trees, &max_mst_degree, &seed)) {
        return nullptr;
    }

    auto* container = static_cast<HcnngContainer*>(PyCapsule_GetPointer(capsule, "vortex.HcnngGraph"));
    if (!container) return nullptr;

    auto ds = resolve_dataset(py_points);
    if (!ds) return nullptr;
    container->points = std::move(ds);

    Py_BEGIN_ALLOW_THREADS
    container->index.build(container->points, min_cluster_size, num_trees, max_mst_degree, seed);
    Py_END_ALLOW_THREADS

    return build_hcnng_stats_dict(container->index.get_stats());
}

static PyObject* py_hcnng_save(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* capsule = nullptr;
    const char* path = nullptr;
    if (!PyArg_ParseTuple(args, "Os", &capsule, &path)) return nullptr;

    auto* container = static_cast<HcnngContainer*>(PyCapsule_GetPointer(capsule, "vortex.HcnngGraph"));
    if (!container) return nullptr;

    bool ok = false;
    Py_BEGIN_ALLOW_THREADS
    ok = container->index.save_graph(path);
    Py_END_ALLOW_THREADS

    if (!ok) {
        PyErr_Format(PyExc_IOError, "Failed to save HCNNG graph to '%s'.", path);
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_hcnng_load(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* capsule = nullptr;
    PyObject* py_points = nullptr;
    const char* path = nullptr;
    if (!PyArg_ParseTuple(args, "OOs", &capsule, &py_points, &path)) return nullptr;

    auto* container = static_cast<HcnngContainer*>(PyCapsule_GetPointer(capsule, "vortex.HcnngGraph"));
    if (!container) return nullptr;

    auto ds = resolve_dataset(py_points);
    if (!ds) return nullptr;
    container->points = std::move(ds);

    bool ok = false;
    Py_BEGIN_ALLOW_THREADS
    ok = container->index.load_graph(container->points, path);
    Py_END_ALLOW_THREADS

    if (!ok) {
        PyErr_Format(PyExc_IOError, "Failed to load HCNNG graph from '%s' (missing or mismatched dataset size).", path);
        return nullptr;
    }
    return build_hcnng_stats_dict(container->index.get_stats());
}

static PyObject* py_hcnng_predict_rng(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* hcnng_cap = nullptr;
    PyObject* py_queries = nullptr;
    int k = 100;
    int max_calc = 300;
    unsigned int seed = 1337;

    if (!PyArg_ParseTuple(args, "OO|iiI", &hcnng_cap, &py_queries, &k, &max_calc, &seed)) return nullptr;
    auto* hcnng = static_cast<HcnngContainer*>(PyCapsule_GetPointer(hcnng_cap, "vortex.HcnngGraph"));
    if (!hcnng) return nullptr;

    Dataset queries;
    if (!parse_dataset(py_queries, queries)) return nullptr;

    const size_t n = hcnng->points->size();
    std::vector<std::vector<int>> preds(queries.size());
    double avg_dist_comps = 0.0;
    double search_ms = 0.0;

    Py_BEGIN_ALLOW_THREADS
    auto t0 = std::chrono::high_resolution_clock::now();
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> entry_dist(0, static_cast<int>(n) - 1);
    std::vector<uint32_t> visit_tags(n, 0);
    uint32_t cur_tag = 0;
    size_t total_evals = 0;

    for (size_t i = 0; i < queries.size(); ++i) {
        int entry_idx = entry_dist(rng);
        auto res = hcnng->index.search_with_tags(queries[i], k, max_calc, entry_idx, visit_tags, cur_tag);
        preds[i] = std::move(res.indices);
        total_evals += res.dist_computations;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    search_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    avg_dist_comps = queries.empty() ? 0.0 : static_cast<double>(total_evals) / queries.size();
    Py_END_ALLOW_THREADS

    PyObject* py_preds = make_py_2d_list(preds);
    return Py_BuildValue("(Nddd)", py_preds, avg_dist_comps, 0.0, search_ms);
}

static PyObject* py_hcnng_predict_kdt(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* hcnng_cap = nullptr;
    PyObject* py_queries = nullptr;
    PyObject* kdt_cap = nullptr;
    int checks = 10;
    int k = 100;
    int max_calc = 300;

    if (!PyArg_ParseTuple(args, "OOO|iii", &hcnng_cap, &py_queries, &kdt_cap, &checks, &k, &max_calc)) return nullptr;
    auto* hcnng = static_cast<HcnngContainer*>(PyCapsule_GetPointer(hcnng_cap, "vortex.HcnngGraph"));
    auto* kdt = static_cast<FlannContainer*>(PyCapsule_GetPointer(kdt_cap, "vortex.FlannKDTree"));
    if (!hcnng || !kdt) return nullptr;

    Dataset queries;
    if (!parse_dataset(py_queries, queries)) return nullptr;

    const size_t n = hcnng->points->size();
    std::vector<std::vector<int>> preds(queries.size());
    double avg_dist_comps = 0.0;
    double seed_ms = 0.0;
    double total_ms = 0.0;

    Py_BEGIN_ALLOW_THREADS
    auto t_start = std::chrono::high_resolution_clock::now();
    std::vector<uint32_t> visit_tags(n, 0);
    uint32_t cur_tag = 0;
    size_t total_evals = 0;
    double seed_ns = 0.0;

    for (size_t i = 0; i < queries.size(); ++i) {
        auto ts0 = std::chrono::high_resolution_clock::now();
        int entry_idx = kdt->tree.query(queries[i], checks, 0.0f);
        auto ts1 = std::chrono::high_resolution_clock::now();
        seed_ns += std::chrono::duration<double, std::nano>(ts1 - ts0).count();

        auto res = hcnng->index.search_with_tags(queries[i], k, max_calc, entry_idx, visit_tags, cur_tag);
        preds[i] = std::move(res.indices);
        total_evals += res.dist_computations;
    }
    auto t_end = std::chrono::high_resolution_clock::now();
    seed_ms = seed_ns / 1e6;
    total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    avg_dist_comps = queries.empty() ? 0.0 : static_cast<double>(total_evals) / queries.size();
    Py_END_ALLOW_THREADS

    PyObject* py_preds = make_py_2d_list(preds);
    return Py_BuildValue("(Nddd)", py_preds, avg_dist_comps, seed_ms, total_ms);
}

static PyObject* py_hcnng_predict_vtx(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* hcnng_cap = nullptr;
    PyObject* py_queries = nullptr;
    PyObject* vtx_cap = nullptr;
    int k = 100;
    int max_calc = 300;

    if (!PyArg_ParseTuple(args, "OOO|ii", &hcnng_cap, &py_queries, &vtx_cap, &k, &max_calc)) return nullptr;
    auto* hcnng = static_cast<HcnngContainer*>(PyCapsule_GetPointer(hcnng_cap, "vortex.HcnngGraph"));
    auto* vtx = static_cast<VortexContainer*>(PyCapsule_GetPointer(vtx_cap, "vortex.Vortex"));
    if (!hcnng || !vtx) return nullptr;

    Dataset queries;
    if (!parse_dataset(py_queries, queries)) return nullptr;

    const size_t n = hcnng->points->size();
    std::vector<std::vector<int>> preds(queries.size());
    double avg_dist_comps = 0.0;
    double seed_ms = 0.0;
    double total_ms = 0.0;

    Py_BEGIN_ALLOW_THREADS
    auto t_start = std::chrono::high_resolution_clock::now();
    std::vector<uint32_t> visit_tags(n, 0);
    uint32_t cur_tag = 0;
    size_t total_evals = 0;
    double seed_ns = 0.0;

    for (size_t i = 0; i < queries.size(); ++i) {
        auto ts0 = std::chrono::high_resolution_clock::now();
        int entry_idx = vtx->index.query(queries[i]);
        auto ts1 = std::chrono::high_resolution_clock::now();
        seed_ns += std::chrono::duration<double, std::nano>(ts1 - ts0).count();

        auto res = hcnng->index.search_with_tags(queries[i], k, max_calc, entry_idx, visit_tags, cur_tag);
        preds[i] = std::move(res.indices);
        total_evals += res.dist_computations;
    }
    auto t_end = std::chrono::high_resolution_clock::now();
    seed_ms = seed_ns / 1e6;
    total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    avg_dist_comps = queries.empty() ? 0.0 : static_cast<double>(total_evals) / queries.size();
    Py_END_ALLOW_THREADS

    PyObject* py_preds = make_py_2d_list(preds);
    return Py_BuildValue("(Nddd)", py_preds, avg_dist_comps, seed_ms, total_ms);
}

// Method table
static PyMethodDef VortexMethods[] = {
    {"dataset_create", py_dataset_create, METH_VARARGS, "Create SharedDataset capsule from array/sequence"},

    {"vortex_create", py_vortex_create, METH_NOARGS, "Create VortexIndex instance"},
    {"vortex_fit", reinterpret_cast<PyCFunction>(py_vortex_fit), METH_VARARGS | METH_KEYWORDS, "Build VortexIndex on dataset"},
    {"vortex_fit_from_hcnng", reinterpret_cast<PyCFunction>(py_vortex_fit_from_hcnng), METH_VARARGS | METH_KEYWORDS, "Build VortexIndex using HCNNG adjacency graph"},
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

    {"hcnng_create", py_hcnng_create, METH_NOARGS, "Create HcnngGraph instance"},
    {"hcnng_fit", reinterpret_cast<PyCFunction>(py_hcnng_fit), METH_VARARGS | METH_KEYWORDS, "Build HcnngGraph on dataset"},
    {"hcnng_save", py_hcnng_save, METH_VARARGS, "Save HcnngGraph adjacency list (.ivecs)"},
    {"hcnng_load", py_hcnng_load, METH_VARARGS, "Load HcnngGraph adjacency list (.ivecs)"},
    {"hcnng_predict_rng", py_hcnng_predict_rng, METH_VARARGS, "Search HcnngGraph with random seeds"},
    {"hcnng_predict_kdt", py_hcnng_predict_kdt, METH_VARARGS, "Search HcnngGraph with FlannKDTree seeds"},
    {"hcnng_predict_vtx", py_hcnng_predict_vtx, METH_VARARGS, "Search HcnngGraph with VortexIndex seeds"},

    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef vortexmodule = {
    PyModuleDef_HEAD_INIT,
    "_vortex",
    "Native C++ implementation of VORTEX, FLANN baselines, and HCNNG",
    -1,
    VortexMethods,
    nullptr, nullptr, nullptr, nullptr
};

PyMODINIT_FUNC PyInit__vortex(void) {
    return PyModule_Create(&vortexmodule);
}
