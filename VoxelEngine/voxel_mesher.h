#ifndef VOXELMESHER_H
#define VOXELMESHER_H

#include <vector>
#include <iostream>
#include <unordered_map>
#include <array>

#include <glm/glm.hpp>

#include "chunk.h"
#include "chunk_provider_concept.h"
#include "types.h"
#include "helpers.h"
#include "logger.h"
#include "profiler.h"

template<typename ChunkType>
struct ChunkData
{
	static const size_t DATA_SIZE = VoxelMesher<ChunkType>::CS_P * VoxelMesher<ChunkType>::CS_P;
	using T = typename ChunkType::ValueType;

	std::array<T, DATA_SIZE> paddedData;
	std::shared_ptr<const ChunkType> center;
	std::shared_ptr<const ChunkType> yPos;
	std::shared_ptr<const ChunkType> yNeg;
	

	template<ChunkProvider<ChunkType> ChunkContainer>
	void GatherData(const ChunkContainer& chunkContainer, const glm::ivec3& chunkLocation)
	{
		PROFILE_FUNCTION();

		// Center
		center = chunkContainer.GetChunk(chunkLocation);

		// X neighbors
		std::shared_ptr<const ChunkType> xPos = chunkContainer.GetChunk(chunkLocation + glm::ivec3(-1, 0, 0));  // right
		std::shared_ptr<const ChunkType> xNeg = chunkContainer.GetChunk(chunkLocation + glm::ivec3(1, 0, 0)); // left

		// Z neighbors
		std::shared_ptr<const ChunkType> zPos = chunkContainer.GetChunk(chunkLocation + glm::ivec3(0, 0, -1));  // forward
		std::shared_ptr<const ChunkType> zNeg = chunkContainer.GetChunk(chunkLocation + glm::ivec3(0, 0, 1)); // backward

		// Y neighbors
		yPos = chunkContainer.GetChunk(chunkLocation + glm::ivec3(0, 1, 0));  // above
		yNeg = chunkContainer.GetChunk(chunkLocation + glm::ivec3(0, -1, 0)); // below

		// copy center chunk opaque data
		auto* data = center->GetOpaqueData();
		for (int i = 0; i < VoxelMesher<ChunkType>::CS; ++i)
		{
			std::memcpy(&paddedData[1 + ((i+1) * VoxelMesher<ChunkType>::CS_P)],
				&data[0 + (i * VoxelMesher<ChunkType>::CS)],
				VoxelMesher<ChunkType>::CS * sizeof(ChunkType::ValueType));
		}

		// copy neighbour z-chunks opaque data
		// z postive
		data = zPos->GetOpaqueData();
		std::memcpy(&paddedData[1],
			&data[0 + (VoxelMesher<ChunkType>::CS - 1) * VoxelMesher<ChunkType>::CS],
			VoxelMesher<ChunkType>::CS * sizeof(ChunkType::ValueType));

		// z negative
		data = zNeg->GetOpaqueData();
		std::memcpy(&paddedData[1 + (VoxelMesher<ChunkType>::CS_P - 1) * VoxelMesher<ChunkType>::CS_P],
			&data[0],
			VoxelMesher<ChunkType>::CS * sizeof(ChunkType::ValueType));

		// x postive
		data = xPos->GetOpaqueData();
		for (int i = 0; i < VoxelMesher<ChunkType>::CS; ++i)
		{
			paddedData[0 + ((i + 1) * VoxelMesher<ChunkType>::CS_P)]
				= data[(VoxelMesher<ChunkType>::CS - 1) + i * VoxelMesher<ChunkType>::CS];
		}

		// x negitive
		data = xNeg->GetOpaqueData();
		for (int i = 0; i < VoxelMesher<ChunkType>::CS; ++i)
		{
			paddedData[(VoxelMesher<ChunkType>::CS_P - 1) + (i + 1) * VoxelMesher<ChunkType>::CS_P]
				= data[0 + i * VoxelMesher<ChunkType>::CS];
		}
	}

	typename VoxelMesher<ChunkType>::VoxelColumnData GetPaddedColumnRowBits(int x, int z) const
	{
		// Reject completely invalid or corner out-of-bounds accesses
		assert((x > 0 && z > 0) || x >= 0 || z >= 0 ||
			(x < VoxelMesher<ChunkType>::CS_P && z < VoxelMesher<ChunkType>::CS_P) ||
			(x != 0 && z != VoxelMesher<ChunkType>::CS_P - 1) ||
			(x != VoxelMesher<ChunkType>::CS_P - 1 && z != 0), "Invalid coordinates");


		return paddedData[x + z * VoxelMesher<ChunkType>::CS_P];
	}
};


template<typename ChunkType>
class VoxelMesher
{
public:
	VoxelMesher();

	template<ChunkProvider<ChunkType> ChunkContainer>
	[[nodiscard]] std::vector<VoxelQuad> MeshChunk(const ChunkContainer& chunkContainer, const glm::ivec3& chunkLocation);

	template<ChunkProvider<ChunkType> ChunkContianer>
	[[nodiscard]] std::vector<VoxelQuad> MeshChunkContainer(const ChunkContianer& chunkContainer);

private:
	static constexpr int CS = ChunkType::Size;
	static constexpr int CS_P = CS + 2;
	static constexpr int CS_2 = CS * CS;
	static constexpr int CS_P2 = CS_P * CS_P;
	static constexpr int CS_P3 = CS_P2 * CS_P;
	inline static uint8_t AO_LUT[512];

	static constexpr std::array<glm::ivec2, 9> ADJACENT_AO_DIRS = {
		glm::ivec2(-1, -1),
		glm::ivec2(-1, 0),
		glm::ivec2(-1, 1),
		glm::ivec2(0, -1),
		glm::ivec2(0, 0),
		glm::ivec2(0, 1),
		glm::ivec2(1, -1),
		glm::ivec2(1, 0),
		glm::ivec2(1, 1)
	};

	friend struct ChunkData<ChunkType>;

private:
	struct FaceKey 
	{
		RGB24AO8 color{};
		uint32_t aoIndex{}; // lower 9 bits

		bool operator==(FaceKey const& other) const noexcept
		{
			return color == other.color && aoIndex == other.aoIndex;
		}
	};

	struct FaceKeyHash 
	{
		size_t operator()(FaceKey const& k) const noexcept {
			return (size_t(k.color) << 16) ^ k.aoIndex;
		}
	};

	using VoxelColumnData = typename ChunkType::ValueType;
	using FaceVisibilityMasks = std::array<VoxelColumnData, CS_2 * 6>;
	using ColorFaceMasksMap = std::unordered_map<FaceKey, FaceVisibilityMasks, FaceKeyHash>;

private:
	inline static QuadMeshData _CompressQuadData(uint8_t x, uint8_t y, uint8_t z, uint8_t w, uint8_t h, uint8_t dir);
	inline ColorFaceMasksMap _SplitVoxelsByColor(uint8_t axis, const ChunkData<ChunkType>& chunkData, FaceVisibilityMasks& faceMasks);

	static void InitAOLUT()
	{
		for (int ao = 0; ao < 512; ao++)
		{
			auto bit = [&](int i) { return (ao >> i) & 1; };

			int TL = bit(0) + bit(1) + bit(3);
			int BL = bit(3) + bit(6) + bit(7);
			int BR = bit(5) + bit(8) + bit(7);
			int TR = bit(1) + bit(2) + bit(5);

			// clamp to 0–3
			TL = TL > 3 ? 3 : TL;
			TR = TR > 3 ? 3 : TR;
			BL = BL > 3 ? 3 : BL;
			BR = BR > 3 ? 3 : BR;

			// pack 4 × 2-bit AO values into 1 byte
			uint8_t packed =
				(BL << 0)
				| (TL << 2)
				| (BR << 4)
				| (TR << 6);

			AO_LUT[ao] = packed;
		}
	}

	static_assert(ADJACENT_AO_DIRS.size() == 9, "AOIndex must be 9 bits");
};


typedef VoxelMesher<Chunk8> VoxelMesher8;
typedef VoxelMesher<Chunk16> VoxelMesher16;
typedef VoxelMesher<Chunk32> VoxelMesher32;

#include "voxel_mesher.tpp"

#endif


