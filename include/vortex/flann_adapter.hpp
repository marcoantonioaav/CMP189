#pragma once

#include "types.hpp"
#include <flann/flann.hpp>
#include <chrono>
#include <vector>
#include <memory>
#include <cassert>

namespace vortex {

class FlannKDTree {
public:
    FlannKDTree() = default;

    void build(const Dataset& points, int num_trees = 1) {
        auto start = std::chrono::high_resolution_clock::now();
        num_points_ = points.size();
        dim_ = points.empty() ? 0 : points[0].size();
        num_trees_ = num_trees;

        flat_data_.resize(num_points_ * dim_);
        for (size_t i = 0; i < num_points_; ++i) {
            for (size_t d = 0; d < dim_; ++d) {
                flat_data_[i * dim_ + d] = points[i][d];
            }
        }

        flann_dataset_ = std::make_unique<flann::Matrix<float>>(flat_data_.data(), num_points_, dim_);
        index_ = std::make_unique<flann::Index<flann::L2<float>>>(
            *flann_dataset_, flann::KDTreeIndexParams(num_trees));
        index_->buildIndex();

        auto end = std::chrono::high_resolution_clock::now();
        build_time_ms_ = std::chrono::duration<double, std::milli>(end - start).count();
    }

    int query(const Point& q, int checks = 32, float eps = 0.0f) const {
        assert(index_ != nullptr);
        std::vector<float> query_flat = q;
        flann::Matrix<float> query_mat(query_flat.data(), 1, dim_);

        std::vector<int> indices(1);
        std::vector<float> dists(1);
        flann::Matrix<int> indices_mat(indices.data(), 1, 1);
        flann::Matrix<float> dists_mat(dists.data(), 1, 1);

        flann::SearchParams params(checks, eps);
        index_->knnSearch(query_mat, indices_mat, dists_mat, 1, params);

        return indices[0];
    }

    double get_build_time_ms() const {
        return build_time_ms_;
    }

    int get_num_trees() const {
        return num_trees_;
    }

private:
    size_t num_points_ = 0;
    size_t dim_ = 0;
    int num_trees_ = 1;
    std::vector<float> flat_data_;
    std::unique_ptr<flann::Matrix<float>> flann_dataset_;
    std::unique_ptr<flann::Index<flann::L2<float>>> index_;
    double build_time_ms_ = 0.0;
};

class FlannKMeansTree {
public:
    FlannKMeansTree() = default;

    void build(const Dataset& points, int branching = 32, int iterations = 11, float cb_index = 0.2f) {
        auto start = std::chrono::high_resolution_clock::now();
        num_points_ = points.size();
        dim_ = points.empty() ? 0 : points[0].size();
        branching_ = branching;
        iterations_ = iterations;
        cb_index_ = cb_index;

        flat_data_.resize(num_points_ * dim_);
        for (size_t i = 0; i < num_points_; ++i) {
            for (size_t d = 0; d < dim_; ++d) {
                flat_data_[i * dim_ + d] = points[i][d];
            }
        }

        flann_dataset_ = std::make_unique<flann::Matrix<float>>(flat_data_.data(), num_points_, dim_);
        flann::KMeansIndexParams params(branching, iterations, flann::FLANN_CENTERS_RANDOM, cb_index);
        index_ = std::make_unique<flann::Index<flann::L2<float>>>(*flann_dataset_, params);
        index_->buildIndex();

        auto end = std::chrono::high_resolution_clock::now();
        build_time_ms_ = std::chrono::duration<double, std::milli>(end - start).count();
    }

    int query(const Point& q, int checks = 32, float eps = 0.0f) const {
        assert(index_ != nullptr);
        std::vector<float> query_flat = q;
        flann::Matrix<float> query_mat(query_flat.data(), 1, dim_);

        std::vector<int> indices(1);
        std::vector<float> dists(1);
        flann::Matrix<int> indices_mat(indices.data(), 1, 1);
        flann::Matrix<float> dists_mat(dists.data(), 1, 1);

        flann::SearchParams params(checks, eps);
        index_->knnSearch(query_mat, indices_mat, dists_mat, 1, params);

        return indices[0];
    }

    double get_build_time_ms() const {
        return build_time_ms_;
    }

    int get_branching() const {
        return branching_;
    }

    int get_iterations() const {
        return iterations_;
    }

private:
    size_t num_points_ = 0;
    size_t dim_ = 0;
    int branching_ = 32;
    int iterations_ = 11;
    float cb_index_ = 0.2f;
    std::vector<float> flat_data_;
    std::unique_ptr<flann::Matrix<float>> flann_dataset_;
    std::unique_ptr<flann::Index<flann::L2<float>>> index_;
    double build_time_ms_ = 0.0;
};

} // namespace vortex

