#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_DLSS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_DLSS_H_

#include "graphics/guest_gpu/pssr.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace Libs::Graphics {
struct GraphicContext;
}

namespace Libs::Graphics::Dlss {

struct D3D11Resource;
struct D3D12Resource;
struct Feature;

class Parameter {
public:
#if defined(_WIN32) && !defined(_MSC_VER)
	// NVIDIA builds NGX with MSVC, which lays out overloaded virtual functions in reverse order of declaration.
	virtual void Set(const char* name, void* value)                     = 0;
	virtual void Set(const char* name, D3D12Resource* value)            = 0;
	virtual void Set(const char* name, D3D11Resource* value)            = 0;
	virtual void Set(const char* name, int value)                       = 0;
	virtual void Set(const char* name, unsigned int value)              = 0;
	virtual void Set(const char* name, double value)                    = 0;
	virtual void Set(const char* name, float value)                     = 0;
	virtual void Set(const char* name, unsigned long long value)        = 0;
	virtual int  Get(const char* name, void** value) const              = 0;
	virtual int  Get(const char* name, D3D12Resource** value) const     = 0;
	virtual int  Get(const char* name, D3D11Resource** value) const     = 0;
	virtual int  Get(const char* name, int* value) const                = 0;
	virtual int  Get(const char* name, unsigned int* value) const       = 0;
	virtual int  Get(const char* name, double* value) const             = 0;
	virtual int  Get(const char* name, float* value) const              = 0;
	virtual int  Get(const char* name, unsigned long long* value) const = 0;
#else
	virtual void Set(const char* name, unsigned long long value)        = 0;
	virtual void Set(const char* name, float value)                     = 0;
	virtual void Set(const char* name, double value)                    = 0;
	virtual void Set(const char* name, unsigned int value)              = 0;
	virtual void Set(const char* name, int value)                       = 0;
	virtual void Set(const char* name, D3D11Resource* value)            = 0;
	virtual void Set(const char* name, D3D12Resource* value)            = 0;
	virtual void Set(const char* name, void* value)                     = 0;
	virtual int  Get(const char* name, unsigned long long* value) const = 0;
	virtual int  Get(const char* name, float* value) const              = 0;
	virtual int  Get(const char* name, double* value) const             = 0;
	virtual int  Get(const char* name, unsigned int* value) const       = 0;
	virtual int  Get(const char* name, int* value) const                = 0;
	virtual int  Get(const char* name, D3D11Resource** value) const     = 0;
	virtual int  Get(const char* name, D3D12Resource** value) const     = 0;
	virtual int  Get(const char* name, void** value) const              = 0;
#endif
	virtual void Reset()                                                = 0;

protected:
	~Parameter() = default;
};

struct Resource {
	VkImageView             view;
	VkImage                 image;
	VkImageSubresourceRange range;
	VkFormat                format;
	uint32_t                width;
	uint32_t                height;
	int32_t                 type;
	uint8_t                 read_write;
};

struct Inputs {
	Resource  color;
	Resource  depth;
	Resource  motion;
	Resource* exposure;
	Resource  output;
};

struct Creation {
	uint32_t output_width;
	uint32_t output_height;
	uint32_t flags;
	int32_t  mode;
	uint32_t min_width;
	uint32_t min_height;
	uint32_t max_width;
	uint32_t max_height;

	bool operator==(const Creation&) const = default;
};

inline constexpr uint32_t FIXED_FLAGS = Pssr::kReverseDepth | Pssr::kAutoExposure;

[[nodiscard]] bool                    Accepts(const Pssr::Request& request);
[[nodiscard]] bool                    Takes(const Creation& creation, const Pssr::Request& request,
                                            const Inputs& inputs);
[[nodiscard]] std::optional<Creation> Choose(Parameter& capabilities, const Pssr::Request& request,
                                             const Inputs& inputs);
void SetCreation(Parameter& parameters, const Creation& creation, uint32_t preset);
void SetEvaluation(Parameter& parameters, const Pssr::Request& request, Inputs& inputs, bool reset);

// KYTY_GAME_DLSS=1: DLSS writes the picture that the game's own FSR 3 pass would have written (see gameUpscaler.cpp).
[[nodiscard]] bool InPlaceOfGame();

void Load();
void AppendExtensions(std::vector<const char*>&                   out,
                      const std::vector<vk::ExtensionProperties>& available, bool device);
void Init(const GraphicContext& graphics, PFN_vkGetInstanceProcAddr get_instance_proc_addr,
          PFN_vkGetDeviceProcAddr get_device_proc_addr);
void                     Shutdown();
[[nodiscard]] Parameter* Capabilities();

[[nodiscard]] Feature* CreateFeature(vk::CommandBuffer command, const Creation& creation);
[[nodiscard]] bool     Evaluate(vk::CommandBuffer command, const Feature* feature,
                                const Pssr::Request& request, Inputs& inputs, bool reset);
void                   ReleaseFeature(Feature* feature);

}

#endif
