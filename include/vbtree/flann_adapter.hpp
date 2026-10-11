#pragma once

#include "types.hpp"
#include <flann/flann.hpp>
#include <chrono>
#include <vector>

namespace vbtree {

class FlannKDTree {
public:
    FlannKDTree() = default;

    void build(const Dataset& points, int leaf_max_size = 10) {
        auto start = std::chrono::high_resolution_clock::now();
        num_points_ = points.size();
        dim_ = points.empty() ? 0 : points[0].size();

        flat_data_.resize(num_points_ * dim_);
        for (size_t i = 0; i < num_points_; ++i) {
            for (size_t d = 0; d < dim_; ++d) {
                flat_data_[i * dim_ + d] = points[i][d];
            }
        }

        flann_dataset_ = std::make_unique<flann::Matrix<float>>(flat_data_.data(), num_points_, dim_);
        // KDTreeSingleIndexParams represents a standard single kd-tree
        index_ = std::make_unique<flann::Index<flann::L2<float>>>(
            *flann_dataset_, flann::KDTreeSingleIndexParams(leaf_max_size));
        index_->buildIndex();

        auto end = std::chrono::high_resolution_clock::now();
        build_time_ms_ = std::chrono::duration<double, std::milli>(end - start).count();
    }

    int query(const Point& q, int checks = -1) const {
        assert(index_ != nullptr);
        std::vector<float> query_flat = q;
        flann::Matrix<float> query_mat(query_flat.data(), 1, dim_);

        std::vector<int> indices(1);
        std::vector<float> dists(1);
        flann::Matrix<int> indices_mat(indices.data(), 1, 1);
        flann::Matrix<float> dists_mat(dists.data(), 1, 1);

        flann::SearchParams params(checks);
        index_->knnSearch(query_mat, indices_mat, dists_mat, 1, params);

        return indices[0];
    }

    double get_build_time_ms() const {
        return build_time_ms_;
    }

private:
    size_t num_points_ = 0;
    size_t dim_ = 0;
    std::vector<float> flat_data_;
    std::unique_ptr<flann::Matrix<float>> flann_dataset_;
    std::unique_ptr<flann::Index<flann::L2<float>>> index_;
    double build_time_ms_ = 0.0;
};

} // namespace vbtree

