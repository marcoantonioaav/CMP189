#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "vbtree/types.hpp"
#include "vbtree/vbtree.hpp"
#include "vbtree/proximity_graph.hpp"
#include "vbtree/vbtree_graph.hpp"
#include "vbtree/flann_adapter.hpp"
#include "vbtree/kdtree.hpp"

#include <vector>
#include <memory>
#include <iostream>

using namespace vbtree;

// Helper: convert Python 2D list/sequence to Dataset (std::vector<Point>)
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

// Helper: convert single point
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
// 1. VBTree Binding
// ============================================================================
struct VBTreeContainer {
    Dataset points;
    VBTree tree;
};

static void vbtree_destructor(PyObject* capsule) {
    auto* obj = static_cast<VBTreeContainer*>(PyCapsule_GetPointer(capsule, "vbtree.VBTree"));
    delete obj;
}

static PyObject* py_vbtree_create(PyObject* self, PyObject* args) {
    auto* container = new VBTreeContainer();
    return PyCapsule_New(container, "vbtree.VBTree", vbtree_destructor);
}

static PyObject* py_vbtree_fit(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_points = nullptr;
    float epsilon = 0.1f;
    float tau_factor = 0.01f;
    int max_depth = 64;

    if (!PyArg_ParseTuple(args, "OO|ffi", &capsule, &py_points, &epsilon, &tau_factor, &max_depth)) {
        return nullptr;
    }
    auto* container = static_cast<VBTreeContainer*>(PyCapsule_GetPointer(capsule, "vbtree.VBTree"));
    if (!container) return nullptr;

    if (!parse_dataset(py_points, container->points)) return nullptr;

    HyperRectangle global_box = HyperRectangle::compute_bounding_box(container->points);
    float delta_0 = global_box.diameter();
    float tau_min = tau_factor * delta_0;

    VBTreeParams params;
    params.epsilon = epsilon;
    params.tau_min = tau_min;
    params.max_depth = static_cast<size_t>(max_depth);

    Py_BEGIN_ALLOW_THREADS
    container->tree.build(container->points, params);
    Py_END_ALLOW_THREADS

    const auto& s = container->tree.get_stats();
    return Py_BuildValue("{s:d,s:K,s:K,s:K,s:K,s:K,s:d}",
                         "build_time_ms", s.build_time_ms,
                         "total_nodes", static_cast<unsigned long long>(s.total_nodes),
                         "leaf_nodes", static_cast<unsigned long long>(s.leaf_nodes),
                         "exact_leaves", static_cast<unsigned long long>(s.exact_leaves),
                         "approx_leaves", static_cast<unsigned long long>(s.approx_leaves),
                         "max_depth", static_cast<unsigned long long>(s.max_depth),
                         "avg_leaf_depth", s.avg_leaf_depth);
}

static PyObject* py_vbtree_query(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_q = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &capsule, &py_q)) return nullptr;

    auto* container = static_cast<VBTreeContainer*>(PyCapsule_GetPointer(capsule, "vbtree.VBTree"));
    if (!container) return nullptr;

    Point q;
    if (!parse_point(py_q, q)) return nullptr;

    int idx = container->tree.query(q);
    return PyLong_FromLong(idx);
}

static PyObject* py_vbtree_predict(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_queries = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &capsule, &py_queries)) return nullptr;

    auto* container = static_cast<VBTreeContainer*>(PyCapsule_GetPointer(capsule, "vbtree.VBTree"));
    if (!container) return nullptr;

    Dataset queries;
    if (!parse_dataset(py_queries, queries)) return nullptr;

    std::vector<int> preds(queries.size());
    Py_BEGIN_ALLOW_THREADS
    for (size_t i = 0; i < queries.size(); ++i) {
        preds[i] = container->tree.query(queries[i]);
    }
    Py_END_ALLOW_THREADS

    return make_py_list(preds);
}

// ============================================================================
// 2. VBTreeGraph Binding
// ============================================================================
struct VBTreeGraphContainer {
    Dataset points;
    VBTreeGraph tree;
};

static void vbtree_graph_destructor(PyObject* capsule) {
    auto* obj = static_cast<VBTreeGraphContainer*>(PyCapsule_GetPointer(capsule, "vbtree.VBTreeGraph"));
    delete obj;
}

static PyObject* py_vbtree_graph_create(PyObject* self, PyObject* args) {
    auto* container = new VBTreeGraphContainer();
    return PyCapsule_New(container, "vbtree.VBTreeGraph", vbtree_graph_destructor);
}

static PyObject* py_vbtree_graph_fit(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_points = nullptr;
    float epsilon = 0.2f;
    float tau_factor = 0.05f;
    int max_depth = 24;
    int k_pool = 48;
    int max_degree = 24;
    int iters = 6;

    if (!PyArg_ParseTuple(args, "OO|ffiiii", &capsule, &py_points, &epsilon, &tau_factor,
                          &max_depth, &k_pool, &max_degree, &iters)) {
        return nullptr;
    }
    auto* container = static_cast<VBTreeGraphContainer*>(PyCapsule_GetPointer(capsule, "vbtree.VBTreeGraph"));
    if (!container) return nullptr;

    if (!parse_dataset(py_points, container->points)) return nullptr;

    HyperRectangle global_box = HyperRectangle::compute_bounding_box(container->points);
    float delta_0 = global_box.diameter();
    float tau_min = tau_factor * delta_0;

    VBTreeGraphParams params;
    params.epsilon = epsilon;
    params.tau_min = tau_min;
    params.max_depth = static_cast<size_t>(max_depth);
    params.k_pool = static_cast<size_t>(k_pool);
    params.max_degree = static_cast<size_t>(max_degree);
    params.nndescent_iters = static_cast<size_t>(iters);

    Py_BEGIN_ALLOW_THREADS
    container->tree.build(container->points, params);
    Py_END_ALLOW_THREADS

    const auto& s = container->tree.get_stats();
    return Py_BuildValue("{s:d,s:d,s:d,s:K,s:K,s:K,s:K,s:K,s:d}",
                         "graph_build_time_ms", s.graph_build_time_ms,
                         "tree_build_time_ms", s.tree_build_time_ms,
                         "total_build_time_ms", s.total_build_time_ms,
                         "total_nodes", static_cast<unsigned long long>(s.total_nodes),
                         "leaf_nodes", static_cast<unsigned long long>(s.leaf_nodes),
                         "exact_leaves", static_cast<unsigned long long>(s.exact_leaves),
                         "approx_leaves", static_cast<unsigned long long>(s.approx_leaves),
                         "max_depth", static_cast<unsigned long long>(s.max_depth),
                         "avg_leaf_depth", s.avg_leaf_depth);
}

static PyObject* py_vbtree_graph_query(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_q = nullptr;
    int max_hops = 0;
    if (!PyArg_ParseTuple(args, "OO|i", &capsule, &py_q, &max_hops)) return nullptr;

    auto* container = static_cast<VBTreeGraphContainer*>(PyCapsule_GetPointer(capsule, "vbtree.VBTreeGraph"));
    if (!container) return nullptr;

    Point q;
    if (!parse_point(py_q, q)) return nullptr;

    int idx = (max_hops <= 0) ? container->tree.query(q) : container->tree.query_with_graph(q, max_hops);
    return PyLong_FromLong(idx);
}

static PyObject* py_vbtree_graph_predict(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_queries = nullptr;
    int max_hops = 0;
    if (!PyArg_ParseTuple(args, "OO|i", &capsule, &py_queries, &max_hops)) return nullptr;

    auto* container = static_cast<VBTreeGraphContainer*>(PyCapsule_GetPointer(capsule, "vbtree.VBTreeGraph"));
    if (!container) return nullptr;

    Dataset queries;
    if (!parse_dataset(py_queries, queries)) return nullptr;

    std::vector<int> preds(queries.size());
    Py_BEGIN_ALLOW_THREADS
    if (max_hops <= 0) {
        for (size_t i = 0; i < queries.size(); ++i) {
            preds[i] = container->tree.query(queries[i]);
        }
    } else {
        for (size_t i = 0; i < queries.size(); ++i) {
            preds[i] = container->tree.query_with_graph(queries[i], max_hops);
        }
    }
    Py_END_ALLOW_THREADS

    return make_py_list(preds);
}

// ============================================================================
// 3. FlannKDTree Binding
// ============================================================================
struct FlannContainer {
    Dataset points;
    FlannKDTree tree;
};

static void flann_destructor(PyObject* capsule) {
    auto* obj = static_cast<FlannContainer*>(PyCapsule_GetPointer(capsule, "vbtree.FlannKDTree"));
    delete obj;
}

static PyObject* py_flann_create(PyObject* self, PyObject* args) {
    auto* container = new FlannContainer();
    return PyCapsule_New(container, "vbtree.FlannKDTree", flann_destructor);
}

static PyObject* py_flann_fit(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_points = nullptr;
    int num_trees = 1;

    if (!PyArg_ParseTuple(args, "OO|i", &capsule, &py_points, &num_trees)) return nullptr;
    auto* container = static_cast<FlannContainer*>(PyCapsule_GetPointer(capsule, "vbtree.FlannKDTree"));
    if (!container) return nullptr;

    if (!parse_dataset(py_points, container->points)) return nullptr;

    Py_BEGIN_ALLOW_THREADS
    container->tree.build(container->points, num_trees);
    Py_END_ALLOW_THREADS

    return PyFloat_FromDouble(container->tree.get_build_time_ms());
}

static PyObject* py_flann_query(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_q = nullptr;
    int checks = 32;
    float eps = 0.0f;
    if (!PyArg_ParseTuple(args, "OO|if", &capsule, &py_q, &checks, &eps)) return nullptr;

    auto* container = static_cast<FlannContainer*>(PyCapsule_GetPointer(capsule, "vbtree.FlannKDTree"));
    if (!container) return nullptr;

    Point q;
    if (!parse_point(py_q, q)) return nullptr;

    int idx = container->tree.query(q, checks, eps);
    return PyLong_FromLong(idx);
}

static PyObject* py_flann_predict(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_queries = nullptr;
    int checks = 32;
    float eps = 0.0f;
    if (!PyArg_ParseTuple(args, "OO|if", &capsule, &py_queries, &checks, &eps)) return nullptr;

    auto* container = static_cast<FlannContainer*>(PyCapsule_GetPointer(capsule, "vbtree.FlannKDTree"));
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
// 4. ReferenceKDTree Binding
// ============================================================================
struct RefKDTreeContainer {
    Dataset points;
    ReferenceKDTree tree;
};

static void ref_kdtree_destructor(PyObject* capsule) {
    auto* obj = static_cast<RefKDTreeContainer*>(PyCapsule_GetPointer(capsule, "vbtree.ReferenceKDTree"));
    delete obj;
}

static PyObject* py_ref_kdtree_create(PyObject* self, PyObject* args) {
    auto* container = new RefKDTreeContainer();
    return PyCapsule_New(container, "vbtree.ReferenceKDTree", ref_kdtree_destructor);
}

static PyObject* py_ref_kdtree_fit(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_points = nullptr;

    if (!PyArg_ParseTuple(args, "OO", &capsule, &py_points)) return nullptr;
    auto* container = static_cast<RefKDTreeContainer*>(PyCapsule_GetPointer(capsule, "vbtree.ReferenceKDTree"));
    if (!container) return nullptr;

    if (!parse_dataset(py_points, container->points)) return nullptr;

    Py_BEGIN_ALLOW_THREADS
    container->tree.build(container->points);
    Py_END_ALLOW_THREADS

    return PyFloat_FromDouble(container->tree.get_build_time_ms());
}

static PyObject* py_ref_kdtree_query(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_q = nullptr;
    int max_checks = -1;
    float eps = 0.0f;
    if (!PyArg_ParseTuple(args, "OO|if", &capsule, &py_q, &max_checks, &eps)) return nullptr;

    auto* container = static_cast<RefKDTreeContainer*>(PyCapsule_GetPointer(capsule, "vbtree.ReferenceKDTree"));
    if (!container) return nullptr;

    Point q;
    if (!parse_point(py_q, q)) return nullptr;

    int idx = container->tree.query(q, max_checks, eps);
    return PyLong_FromLong(idx);
}

static PyObject* py_ref_kdtree_predict(PyObject* self, PyObject* args) {
    PyObject* capsule = nullptr;
    PyObject* py_queries = nullptr;
    int max_checks = -1;
    float eps = 0.0f;
    if (!PyArg_ParseTuple(args, "OO|if", &capsule, &py_queries, &max_checks, &eps)) return nullptr;

    auto* container = static_cast<RefKDTreeContainer*>(PyCapsule_GetPointer(capsule, "vbtree.ReferenceKDTree"));
    if (!container) return nullptr;

    Dataset queries;
    if (!parse_dataset(py_queries, queries)) return nullptr;

    std::vector<int> preds(queries.size());
    Py_BEGIN_ALLOW_THREADS
    for (size_t i = 0; i < queries.size(); ++i) {
        preds[i] = container->tree.query(queries[i], max_checks, eps);
    }
    Py_END_ALLOW_THREADS

    return make_py_list(preds);
}

// Method table
static PyMethodDef VbTreeMethods[] = {
    {"vbtree_create", py_vbtree_create, METH_NOARGS, "Create VBTree instance"},
    {"vbtree_fit", py_vbtree_fit, METH_VARARGS, "Build VBTree on dataset"},
    {"vbtree_query", py_vbtree_query, METH_VARARGS, "Query single point in VBTree"},
    {"vbtree_predict", py_vbtree_predict, METH_VARARGS, "Query batch of points in VBTree"},

    {"vbtree_graph_create", py_vbtree_graph_create, METH_NOARGS, "Create VBTreeGraph instance"},
    {"vbtree_graph_fit", py_vbtree_graph_fit, METH_VARARGS, "Build VBTreeGraph on dataset"},
    {"vbtree_graph_query", py_vbtree_graph_query, METH_VARARGS, "Query single point in VBTreeGraph"},
    {"vbtree_graph_predict", py_vbtree_graph_predict, METH_VARARGS, "Query batch of points in VBTreeGraph"},

    {"flann_create", py_flann_create, METH_NOARGS, "Create FlannKDTree instance"},
    {"flann_fit", py_flann_fit, METH_VARARGS, "Build FlannKDTree on dataset"},
    {"flann_query", py_flann_query, METH_VARARGS, "Query single point in FlannKDTree"},
    {"flann_predict", py_flann_predict, METH_VARARGS, "Query batch of points in FlannKDTree"},

    {"ref_kdtree_create", py_ref_kdtree_create, METH_NOARGS, "Create ReferenceKDTree instance"},
    {"ref_kdtree_fit", py_ref_kdtree_fit, METH_VARARGS, "Build ReferenceKDTree on dataset"},
    {"ref_kdtree_query", py_ref_kdtree_query, METH_VARARGS, "Query single point in ReferenceKDTree"},
    {"ref_kdtree_predict", py_ref_kdtree_predict, METH_VARARGS, "Query batch of points in ReferenceKDTree"},

    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef vbtreemodule = {
    PyModuleDef_HEAD_INIT,
    "_vbtree",
    "Native C++ implementation of VB-Tree, VB-Tree-Graph, FLANN KD-Tree and Reference KD-Tree",
    -1,
    VbTreeMethods
};

PyMODINIT_FUNC PyInit__vbtree(void) {
    return PyModule_Create(&vbtreemodule);
}

