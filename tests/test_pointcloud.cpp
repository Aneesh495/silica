#include "test_framework.hpp"
#include "silica/silica.hpp"
#include <cmath>
#include <limits>
#include <exception>

using namespace silica;

SILICA_TEST(PointCloud, MortonCodeOrdering) {
    auto context = core::Context::create();
    auto queue = core::CommandQueue::create(context);

    pointcloud::PointCloudEngine engine(context, queue);

    std::vector<cl_float4> points = {
        {0.0f, 0.0f, 0.0f, 1.0f},
        {1.0f, 0.0f, 0.0f, 1.0f},
        {0.0f, 1.0f, 0.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f}
    };

    auto pt_buf = core::Buffer::create_from_host<cl_float4>(context, queue, points);
    std::array<float, 3> b_min = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> b_max = {1.0f, 1.0f, 1.0f};

    auto morton_buf = engine.compute_morton_codes(pt_buf, points.size(), b_min, b_max);
    ASSERT_TRUE(morton_buf != nullptr);

    std::vector<uint32_t> codes(points.size());
    morton_buf->read_vector(queue, codes);

    // Origin (0,0,0) should have Morton code 0
    ASSERT_EQ(codes[0], 0u);
    // (1,1,1) should have highest Morton code
    ASSERT_TRUE(codes[3] > codes[0]);
}

SILICA_TEST(PointCloud, VoxelGridDownsampling) {
    auto context = core::Context::create();
    auto queue = core::CommandQueue::create(context);

    pointcloud::PointCloudEngine engine(context, queue);

    // 100 points clustered inside a 0.01 box
    std::vector<cl_float4> points;
    for (int i = 0; i < 100; ++i) {
        float f = static_cast<float>(i) * 0.0001f;
        points.push_back({f, f, f, 1.0f});
    }

    auto in_buf = core::Buffer::create_from_host<cl_float4>(context, queue, points);
    size_t out_count = 0;
    std::array<float, 3> origin = {-1.0f, -1.0f, -1.0f};
    std::array<int, 3> dims = {64, 64, 64};

    auto downsampled = engine.downsample_voxel_grid(in_buf, points.size(), 0.1f, origin, dims, out_count);
    ASSERT_TRUE(downsampled != nullptr);

    // All points fall into the same voxel cell, so out_count should be exactly 1
    ASSERT_EQ(out_count, 1u);
}

SILICA_TEST(PointCloud, NormalEstimationPCA) {
    auto context = core::Context::create();
    auto queue = core::CommandQueue::create(context);

    pointcloud::PointCloudEngine engine(context, queue);

    // Flat horizontal plane at z = 0
    std::vector<cl_float4> plane_pts;
    for (int y = -5; y <= 5; ++y) {
        for (int x = -5; x <= 5; ++x) {
            plane_pts.push_back({static_cast<float>(x), static_cast<float>(y), 0.0f, 1.0f});
        }
    }

    auto in_buf = core::Buffer::create_from_host<cl_float4>(context, queue, plane_pts);
    auto normals_buf = engine.estimate_normals(in_buf, plane_pts.size(), {0.0f, 0.0f, 10.0f}, 16);
    ASSERT_TRUE(normals_buf != nullptr);

    std::vector<cl_float4> normals(plane_pts.size());
    normals_buf->read_vector(queue, normals);

    // Normal at center should point predominantly in +Z direction
    size_t center_idx = plane_pts.size() / 2;
    ASSERT_TRUE(std::abs(normals[center_idx].s[2]) > 0.5f);
}

SILICA_TEST(PointCloud, VoxelPopulationConcentration) {
    auto context = core::Context::create();
    auto queue = core::CommandQueue::create(context);
    pointcloud::PointCloudEngine engine(context, queue);
    std::vector<cl_float4> points(100, cl_float4{0.1f, 0.1f, 0.1f, 1.0f});
    points.push_back({1.1f, 0.1f, 0.1f, 1.0f});
    points.push_back({-1.0f, 0.1f, 0.1f, 1.0f});
    auto buf = core::Buffer::create_from_host<cl_float4>(context, queue, points);
    size_t out_count = 0;
    pointcloud::VoxelPopulation density;
    auto result = engine.downsample_voxel_grid(buf, points.size(), 1.0f,
                                               {0,0,0}, {2,1,1}, out_count, &density);
    ASSERT_TRUE(result != nullptr);
    ASSERT_EQ(out_count, 2u);
    ASSERT_EQ(density.occupied_cells, 2u);
    ASSERT_EQ(density.accepted_points, 101u);
    ASSERT_EQ(density.outside_points, 1u);
    ASSERT_EQ(density.max_cell_population, 100u);
    ASSERT_TRUE(std::abs(density.effective_cells - 10201.0/10001.0) < 1e-9);
}

SILICA_TEST(PointCloud, VoxelPhaseAnalyticAndNativeSweep) {
    using pointcloud::voxel_phase_coassignment_probability;
    const std::array<double, 3> a{1.0, 1.0, 1.0};
    const std::array<double, 3> b{1.25, 1.0, 1.0};
    ASSERT_TRUE(std::abs(voxel_phase_coassignment_probability(a, b, 1.0) - 0.75) < 1e-12);
    ASSERT_TRUE(std::abs(voxel_phase_coassignment_probability(a, {1.25, 1.5, 1.0}, 1.0) - 0.375) < 1e-12);
    ASSERT_TRUE(voxel_phase_coassignment_probability(a, a, 1.0) == 1.0);
    ASSERT_TRUE(voxel_phase_coassignment_probability(a, {2.0, 1.0, 1.0}, 1.0) == 0.0);
    bool rejected = false;
    try { (void)voxel_phase_coassignment_probability(a, b, 0.0); }
    catch (const std::exception&) { rejected = true; }
    ASSERT_TRUE(rejected);
    rejected = false;
    try { (void)voxel_phase_coassignment_probability(a, {1.0, 1.0, std::numeric_limits<double>::infinity()}, 1.0); }
    catch (const std::exception&) { rejected = true; }
    ASSERT_TRUE(rejected);
    ASSERT_TRUE(voxel_phase_coassignment_probability({-3.0, 5.0, -1.0}, {-2.75, 5.0, -1.0}, 1.0) == 0.75);

    auto context = core::Context::create();
    auto queue = core::CommandQueue::create(context);
    pointcloud::PointCloudEngine engine(context, queue);
    std::vector<cl_float4> points{{1.0f,1.0f,1.0f,1.0f}, {1.25f,1.0f,1.0f,1.0f}};
    auto buf = core::Buffer::create_from_host<cl_float4>(context, queue, points);
    size_t coassigned = 0;
    for (int phase = 0; phase < 16; ++phase) {
        const float origin = -1.0f + static_cast<float>(phase) / 16.0f;
        size_t output_count = 0;
        pointcloud::VoxelPopulation population;
        auto result = engine.downsample_voxel_grid(buf, points.size(), 1.0f, {origin,0,0},
                                                   {4,4,4}, output_count, &population);
        ASSERT_TRUE(result != nullptr);
        ASSERT_EQ(population.accepted_points, 2u);
        ASSERT_EQ(population.outside_points, 0u);
        ASSERT_TRUE(output_count == 1 || output_count == 2);
        coassigned += output_count == 1;
    }
    ASSERT_EQ(coassigned, 12u);
    ASSERT_TRUE(std::abs(static_cast<double>(coassigned)/16.0 -
                         voxel_phase_coassignment_probability(a, b, 1.0)) < 1e-12);
}
