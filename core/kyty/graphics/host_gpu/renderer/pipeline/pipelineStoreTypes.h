#pragma once

#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <filesystem>
#include <memory>

namespace Libs::Graphics {

struct ShaderProgramKey {
	ShaderType            stage           = ShaderType::Unknown;
	uint64_t              hash            = 0;
	uint32_t              user_data_count = 0;
	std::vector<uint32_t> static_state;

	bool operator==(const ShaderProgramKey&) const = default;
};

// Where the SPIR-V of a module lies in the shader store.
struct StoredCode {
	std::shared_ptr<const std::filesystem::path> path;
	uint64_t                                     offset = 0;
	uint32_t                                     size   = 0;
	bool                                         plain  = false;
};

struct ShaderModule {
	uint64_t                                     id     = 0;
	vk::ShaderModule                             module = nullptr;
	ShaderRecompiler::IR::CompiledShaderInfo     info;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	std::vector<uint32_t>                        function_code;
	std::vector<vk::Format>                      vertex_formats;
	std::vector<RectListParameter>               rect_parameters;
	bool                                         mesh_task = false;
	uint32_t                                     spirv_words = 0;
	std::shared_ptr<const ShaderModule>          plain;
	bool                                         guest_traversal = false;
	const ShaderRecompiler::IR::ResourcePlan*    plan = nullptr;

	[[nodiscard]] bool HasCode() const {
#if defined(ANYPS5_KYTY)
		if (stored.path != nullptr) return true;
#endif
		return module != nullptr;
	}
#if defined(ANYPS5_KYTY)
	mutable bool                                 pipeline_requested = false;
	bool                                         shared_variant     = false;
	StoredCode                                   stored; // without a handle: StageModule makes one for the time a pipeline is created
#endif
};

#if defined(ANYPS5_KYTY)
// The handle of a module while a pipeline is created from it. The driver keeps some 300 KiB for every module that exists, and most
// modules of a store are not used in a session. After the disk-backed pipelines of larp-more-better (pipeline/make.rs, GPL-3.0-or-later).
class StageModule {
public:
	StageModule(const ShaderModule& module, vk::Device device);
	~StageModule();
	KYTY_CLASS_NO_COPY(StageModule);

	[[nodiscard]] vk::ShaderModule Handle() const { return m_handle; }

private:
	vk::Device       m_device;
	vk::ShaderModule m_handle = nullptr;
	bool             m_owned  = false;
};
#endif

inline constexpr uint64_t PlainModuleIdXor = 0x9e3779b97f4a7c15ull;

}
