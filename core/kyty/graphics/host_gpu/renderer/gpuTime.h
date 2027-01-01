#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTIME_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTIME_H_

#include <cstddef>
#include <cstdint>
#include <string>

namespace Libs::Graphics {

class CommandBuffer;
class CommandScheduler;

namespace GpuTime {

[[nodiscard]] bool ReadSwitch();

[[nodiscard]] inline bool Enabled() {
	static const bool enabled = ReadSwitch();
	return enabled;
}

void BeginBuffer(CommandScheduler& scheduler, CommandBuffer& buffer);
void EndBuffer(CommandScheduler& scheduler, CommandBuffer& buffer);
void BeforeWork(CommandBuffer& buffer);
void AfterDraw(CommandBuffer& buffer, uint64_t vertex_hash, uint64_t pixel_hash);
void AfterDispatch(CommandBuffer& buffer, uint64_t compute_hash);
void NoteFlip();

struct DrawTarget {
	uint64_t depth_view = 0;
	uint32_t width      = 0;
	uint32_t height     = 0;
	uint32_t instances  = 0;
	bool     indirect   = false;
};
void NoteDraw(uint64_t vertex_hash, uint64_t pixel_hash, const DrawTarget& target);

[[nodiscard]] uint32_t InternMarker(const char* text, size_t max_bytes);
void                   SetMarker(uint32_t marker);
[[nodiscard]] uint32_t CurrentMarker();
[[nodiscard]] std::string CurrentMarkerText();
void                   ReportUnfinished(uint64_t tick);

#if defined(KYTY_LIVE_TEST)
// Why the GPU had nothing to do between two command buffers: when the execution thread finished the next one, what it waited for meanwhile,
// and when the recording thread handed it to the driver.
enum class Idle : uint8_t { Gpu, Operation, HostCopies, Count };

class IdleScope {
public:
	explicit IdleScope(Idle what);
	~IdleScope();

private:
	int64_t m_start = 0;
	Idle    m_what;
};

inline thread_local const char* t_flush_site = "-";
void NoteEnqueued(CommandScheduler& scheduler, uint64_t tick);
void NoteQueued(uint64_t tick);
#endif

}

}

#if defined(KYTY_LIVE_TEST)
#define KYTY_FLUSH_SITE(site) Libs::Graphics::GpuTime::t_flush_site = site
#define KYTY_IDLE_SCOPE(what) const Libs::Graphics::GpuTime::IdleScope idle_scope(Libs::Graphics::GpuTime::Idle::what)
#else
#define KYTY_FLUSH_SITE(site) static_cast<void>(0)
#define KYTY_IDLE_SCOPE(what) static_cast<void>(0)
#endif

#endif
