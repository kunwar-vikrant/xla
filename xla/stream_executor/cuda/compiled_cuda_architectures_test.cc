/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/stream_executor/cuda/compiled_cuda_architectures.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <optional>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"

namespace stream_executor::cuda {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using FeatureExtension = CudaComputeCapability::FeatureExtension;

TEST(CompiledCudaArchitecturesTest, ParseValidEntries) {
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_80"),
              IsOkAndHolds(CompiledCudaArchitecture{CudaComputeCapability(8, 0),
                                                    /*includes_ptx=*/false}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_86"),
              IsOkAndHolds(CompiledCudaArchitecture{CudaComputeCapability(8, 6),
                                                    /*includes_ptx=*/false}));
  EXPECT_THAT(
      ParseCompiledCudaArchitecture("sm_90a"),
      IsOkAndHolds(CompiledCudaArchitecture{
          CudaComputeCapability(9, 0, FeatureExtension::kAcceleratedFeatures),
          /*includes_ptx=*/false}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_100f"),
              IsOkAndHolds(CompiledCudaArchitecture{
                  CudaComputeCapability(
                      10, 0, FeatureExtension::kFamilyCompatibleFeatures),
                  /*includes_ptx=*/false}));
  EXPECT_THAT(
      ParseCompiledCudaArchitecture("sm_103a"),
      IsOkAndHolds(CompiledCudaArchitecture{
          CudaComputeCapability(10, 3, FeatureExtension::kAcceleratedFeatures),
          /*includes_ptx=*/false}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("compute_90"),
              IsOkAndHolds(CompiledCudaArchitecture{CudaComputeCapability(9, 0),
                                                    /*includes_ptx=*/true}));
  EXPECT_THAT(
      ParseCompiledCudaArchitecture("compute_120"),
      IsOkAndHolds(CompiledCudaArchitecture{CudaComputeCapability(12, 0),
                                            /*includes_ptx=*/true}));
  EXPECT_THAT(
      ParseCompiledCudaArchitecture("compute_100a"),
      IsOkAndHolds(CompiledCudaArchitecture{
          CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
          /*includes_ptx=*/true}));
}

TEST(CompiledCudaArchitecturesTest, ParseInvalidEntries) {
  for (const char* invalid : {"", "gfx942", "sm_", "sm_8", "sm_1000", "sm_100x",
                              "sm_ab", "sm_-80", "compute_", "compute_9"}) {
    EXPECT_THAT(ParseCompiledCudaArchitecture(invalid),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << "input=" << invalid;
  }
}

TEST(CompiledCudaArchitecturesTest, HasCompiledCubinForMatchesCompatibility) {
  const std::vector<CompiledCudaArchitecture> archs = {
      {CudaComputeCapability(8, 0), /*includes_ptx=*/false},
      {CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
       /*includes_ptx=*/false},
      {CudaComputeCapability(10, 3, FeatureExtension::kAcceleratedFeatures),
       /*includes_ptx=*/false},
  };

  EXPECT_FALSE(HasCompiledCubinFor(CudaComputeCapability(7, 5), archs));
  EXPECT_TRUE(HasCompiledCubinFor(CudaComputeCapability(8, 0), archs));
  EXPECT_TRUE(HasCompiledCubinFor(CudaComputeCapability(8, 6), archs));
  EXPECT_TRUE(HasCompiledCubinFor(CudaComputeCapability(8, 9), archs));
  EXPECT_FALSE(HasCompiledCubinFor(
      CudaComputeCapability(9, 0, FeatureExtension::kAcceleratedFeatures),
      archs));
  EXPECT_TRUE(HasCompiledCubinFor(
      CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
      archs));
  EXPECT_FALSE(HasCompiledCubinFor(
      CudaComputeCapability(10, 1, FeatureExtension::kAcceleratedFeatures),
      archs));
  EXPECT_TRUE(HasCompiledCubinFor(
      CudaComputeCapability(10, 3, FeatureExtension::kAcceleratedFeatures),
      archs));
  EXPECT_FALSE(HasCompiledCubinFor(CudaComputeCapability(12, 0), archs));

  // Non-accelerated sm_100 (OSS style) covers later minor Blackwell targets.
  const std::vector<CompiledCudaArchitecture> oss_blackwell = {
      {CudaComputeCapability(10, 0), /*includes_ptx=*/false},
  };
  EXPECT_TRUE(HasCompiledCubinFor(
      CudaComputeCapability(10, 3, FeatureExtension::kAcceleratedFeatures),
      oss_blackwell));
  EXPECT_FALSE(
      HasCompiledCubinFor(CudaComputeCapability(12, 0), oss_blackwell));
}

TEST(CompiledCudaArchitecturesTest,
     BestCompiledPtxForSelectsHighestCompatible) {
  const std::vector<CompiledCudaArchitecture> archs = {
      {CudaComputeCapability(8, 0), /*includes_ptx=*/true},
      {CudaComputeCapability(9, 0), /*includes_ptx=*/true},
      {CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
       /*includes_ptx=*/false},
  };

  EXPECT_EQ(BestCompiledPtxFor(CudaComputeCapability(7, 5), archs),
            std::nullopt);
  EXPECT_EQ(BestCompiledPtxFor(CudaComputeCapability(8, 6), archs),
            CudaComputeCapability(8, 0));
  EXPECT_EQ(
      BestCompiledPtxFor(
          CudaComputeCapability(9, 0, FeatureExtension::kAcceleratedFeatures),
          archs),
      CudaComputeCapability(9, 0));
  EXPECT_EQ(
      BestCompiledPtxFor(
          CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
          archs),
      CudaComputeCapability(9, 0));
}

TEST(CompiledCudaArchitecturesTest, BuildConfiguredArchitecturesAreConsistent) {
  for (const CompiledCudaArchitecture& arch : CompiledCudaArchitectures()) {
    EXPECT_GE(arch.compute_capability.major, 3);
    EXPECT_TRUE(HasCompiledCubinFor(arch.compute_capability));
  }
}

}  // namespace
}  // namespace stream_executor::cuda
