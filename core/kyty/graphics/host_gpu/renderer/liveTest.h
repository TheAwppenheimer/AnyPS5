#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LIVETEST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LIVETEST_H_

#include <cstdint>
#include <string>

namespace Libs::Graphics {

class CommandBuffer;
class Image;
class RenderContext;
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
//   picture <step>                       saves every <step>th pixel of every frame
//   dump cs|ps <hash> [KiB] [image KiB] [n] [rows]  saves the inputs and outputs of the shader (n frames, all without n;
//                                                   of images only the top rows)
// Without the file nothing changes. The results go to live_log.txt and live_data.bin.
namespace LiveTest {

#if defined(KYTY_LIVE_TEST)

[[nodiscard]] bool     Active();
[[nodiscard]] bool     Ordered();
[[nodiscard]] bool     FinishAtFlip();
[[nodiscard]] bool     SharedStencil();
[[nodiscard]] bool     PlaneLog();
[[nodiscard]] bool     TakeTextureList();
[[nodiscard]] bool     Watches(uint64_t address, uint64_t size);
void                   NoteWatched(const char* what, uint64_t address, uint64_t size, uint64_t other);
[[nodiscard]] bool     TakeReload();
[[nodiscard]] uint32_t SplitCheckPeriod(uint32_t configured);
[[nodiscard]] bool     SkipDispatch(uint64_t hash);
[[nodiscard]] bool     SkipDraw(uint64_t vertex_hash, uint64_t pixel_hash, uint32_t width, uint32_t height);

void BeforeShader(RenderContext& context, CommandBuffer& buffer, uint64_t hash, bool pixel,
                  const PreparedBindings& bindings);
void AfterShader(RenderContext& context, CommandBuffer& buffer, const PreparedBindings& bindings);
void SavePicture(RenderContext& context, CommandBuffer& buffer, Image& image);
void Note(const std::string& text);
void NoteTarget(const std::string& text);
void NoteFill(uint64_t address, uint32_t value, uint64_t hash);
void AtFlip(uint64_t flip);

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

#endif
