#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LIVETEST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LIVETEST_H_

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "graphics/host_gpu/vulkanCommon.h"
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

class CommandBuffer;
class Image;
class RenderContext;
struct GraphicContext;
struct PreparedBindings;

// Debug switches that change while the game runs, only in builds with -DKYTY_LIVE_TEST=ON. With KYTY_GPU_TIME=1, live.txt in the working directory is read
// again at every flip after it changed, one rule per line:
//   note <text>                          names the phase in live_log.txt
//   skip cs|vs|ps <hash> [n]             leaves the dispatch or draw out (only the nth of each frame when n is given)
//   skip marker <name>                   leaves out all draws and dispatches under a game marker
//   skip target <width>x<height>         leaves out draws with this render area
//   order                                full barrier before every render pass and dispatch
//   finish                               waits for the GPU at every flip
//   split <n>                            KYTY_WAVE_SPLIT_CHECK=<n> from now on
//   shared stencil                       all stencil planes of a depth buffer share one host image again (the old way)
//   planes                               logs which stencil plane every depth target uses and how images are swapped
//   watch <address> <size>               logs what fills, copies, uploads or replaces images and buffers in this range (hex)
//   textures                             lists the sampled textures and how many of their 64 KiB blocks are empty, once
//   reload                               uploads all sampled textures from guest memory again, once
//   gc <pressure> <critical>             video memory in MiB from which the caches free more and as much as they can, until changed
//   pairs <hash>                         runs this compute shader in lane pairs instead of split across two subgroups
//   serial                               counts the dispatches that run group by group for ordered append, every 10 s
//   nocounters                           shaders do not count the texture detail they sample (GET_LOD_STATS)
//   parallel                             runs these as one dispatch
//   bothdlss                             KYTY_GAME_DLSS runs the game's own upscaler first, to compare the two
//   nodlss                               KYTY_GAME_DLSS leaves the picture of the game's own upscaler
//   mem <address> <size>                 saves this memory once: kind 1 as the GPU sees it, kind 2 as the CPU does (hex)
//   residency                            maps the video memory and times a copy from every block, once
//   waits                                what the execution thread and the command processor wait for, every 10 s
//   stages <step> [n] [ps hash]          saves every <step>th pixel of the colour target whenever the game marker changes, of the flat images a
//                                        dispatch wrote, and of the target after the draws with this shader, n frames
//   around <ps hash> [step] [n]          light: only the target before and after the first draw with this shader and its 7th image
//   picture <step>                       saves every <step>th pixel of every frame
//   dump step <marker> [KiB] [image KiB] [n]  the same for all dispatches under a game marker (one word)
//   dump cs|ps <hash> [KiB] [image KiB] [n] [rows]  saves the inputs and outputs of the shader (n frames, all without n;
//                                                   of images only the top rows)
// Without the file nothing changes. The results go to live_log.txt and live_data.bin.
namespace LiveTest {

#if defined(KYTY_LIVE_TEST)

[[nodiscard]] bool     Active();
[[nodiscard]] bool     Ordered();
[[nodiscard]] bool     FinishAtFlip();
[[nodiscard]] bool     SharedStencil();
[[nodiscard]] bool     GameUpscalerKept();
[[nodiscard]] bool     GameUpscalerBoth();
[[nodiscard]] bool     PlaneLog();
[[nodiscard]] bool     TakeTextureList();
[[nodiscard]] bool     TakeImageList();
[[nodiscard]] bool     Watches(uint64_t address, uint64_t size);
void                   NoteWatched(const char* what, uint64_t address, uint64_t size, uint64_t other);
[[nodiscard]] bool     TakeReload();
struct MemoryUser {
	VmaAllocation allocation = nullptr;
	std::string   kind;
	uint64_t      address = 0;
	uint64_t      size    = 0;
	uint64_t      age     = 0;
};
[[nodiscard]] bool     TakeResidency();
void                   DumpMemory(RenderContext& context);
// Writes a line to memory_steps.txt when the video memory of the process changed by 8 MiB or more since the last call.
void                   MemoryStep(const GraphicContext& graphics, const char* where, uint64_t number = 0);
void                   Residency(RenderContext& context);
[[nodiscard]] bool     CollectLimits(uint64_t& pressure, uint64_t& critical);
[[nodiscard]] uint32_t SplitCheckPeriod(uint32_t configured);
[[nodiscard]] bool     SkipDispatch(uint64_t hash);
[[nodiscard]] bool     ForcePairs(uint64_t hash);
[[nodiscard]] bool     Parallel(uint64_t hash, uint32_t groups, uint32_t mode, bool serial);
[[nodiscard]] bool     SkipDraw(uint64_t vertex_hash, uint64_t pixel_hash, uint32_t width, uint32_t height);

void BeforeShader(RenderContext& context, CommandBuffer& buffer, uint64_t hash, bool pixel,
                  const PreparedBindings& bindings);
// With "dump ps <hash>": also the buffers of the vertex stage (index 100 and up), the arguments (200) and the indices (201) of the draw.
struct DrawSource {
	vk::Buffer buffer = nullptr;
	uint64_t   offset = 0;
	uint64_t   size   = 0;
};
void BeforeDraw(RenderContext& context, CommandBuffer& buffer, uint64_t pixel_hash, const PreparedBindings& vertex, DrawSource args,
                DrawSource indices, const std::string& text);
void DrawUnder(RenderContext& context, CommandBuffer& buffer, std::span<const PreparedBindings> stages, uint64_t depth, const std::string& note);
void BeforeDrawStage(RenderContext& context, CommandBuffer& buffer, uint64_t pixel_hash, const PreparedBindings& stage, uint32_t number);
void AfterShader(RenderContext& context, CommandBuffer& buffer, const PreparedBindings& bindings);
void SavePicture(RenderContext& context, CommandBuffer& buffer, Image& image, uint64_t hash = 0, uint32_t step = 0, uint32_t nth = 0,
                 uint32_t index = 0);
// Before a draw into this colour target: saves it when the marker is another one than at the last call.
void SaveStage(RenderContext& context, CommandBuffer& buffer, Image& image);
// After the draw with the shader of "stages <step> <n> <hash>": saves its colour target.
void SaveBeforeDraw(RenderContext& context, CommandBuffer& buffer, Image& image, uint64_t pixel_hash);
void SaveAfterDraw(RenderContext& context, CommandBuffer& buffer, Image& image, uint64_t pixel_hash, const PreparedBindings& pixel);
void Note(const std::string& text);
void NoteTarget(const std::string& text);
void NoteFill(uint64_t address, uint32_t value, uint64_t hash);
void AtFlip(uint64_t flip);

void                      NoteReader(char kind, uint64_t code);
void                      NoteReaderHash(uint64_t hash);
void                      NoteWritten(uint64_t address, uint64_t size);
[[nodiscard]] const char* EnterSite(const char* site);

class SiteScope {
public:
	explicit SiteScope(const char* site): m_previous(EnterSite(site)) {}
	~SiteScope() { (void)EnterSite(m_previous); }

private:
	const char* m_previous;
};

class WaitScope {
public:
	WaitScope(const char* how, uint64_t address, uint64_t size);
	~WaitScope();

private:
	const char* m_how;
	uint64_t    m_address;
	uint64_t    m_size;
	int64_t     m_start = 0;
};

#else

[[nodiscard]] constexpr bool     SharedStencil() { return false; }
[[nodiscard]] constexpr bool     PlaneLog() { return false; }
[[nodiscard]] constexpr uint32_t SplitCheckPeriod(uint32_t configured) { return configured; }

inline void Note(const std::string&) {}
inline void NoteTarget(const std::string&) {}
inline void NoteFill(uint64_t, uint32_t, uint64_t) {}

#endif

}

}

#if defined(KYTY_LIVE_TEST)
#define KYTY_LIVE_WATCH(what, address, size, other)                                                  \
	do {                                                                                          \
		if (Libs::Graphics::LiveTest::Watches(address, size)) {                                   \
			Libs::Graphics::LiveTest::NoteWatched(what, address, size, other);                    \
		}                                                                                         \
	} while (false)
#else
#define KYTY_LIVE_WATCH(what, address, size, other) static_cast<void>(0)
#endif

#if defined(KYTY_LIVE_TEST)
#define KYTY_LIVE_SITE(site) const Libs::Graphics::LiveTest::SiteScope live_site(site)
#define KYTY_LIVE_WAIT(how, address, size) const Libs::Graphics::LiveTest::WaitScope live_wait(how, address, size)
#else
#define KYTY_LIVE_SITE(site) static_cast<void>(0)
#define KYTY_LIVE_WAIT(how, address, size) static_cast<void>(0)
#endif

#endif
