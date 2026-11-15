"""Temporal windows that follow a continuation draft's clips.

A continuation draft samples clip 1 over its own frames, then each further clip
over a window that starts its hidden overlap before the previous clip ends.
H3 Regenerate Clip Windows lists those windows, one node per clip, for the
planner. Refining in them gives every clip's conditioning exactly the frames
it was drafted on, so prompt timelines and first/last-frame anchors stay in
place. The windows may differ in length; core context windows fuse them over
the overlaps at every step.
"""

# Core's static schedule needs one window length; the planner sets these windows through its own schedule.
SCHEDULE_NAME = "h3_regenerate_clip_windows"
CLIP_WINDOWS = "H3_CLIP_WINDOWS"


def latent_tokens(frames):
    """Video tokens of a 17n + 5 frame clip, or of 17n new frames."""
    return frames // 17 * 5 + (2 if frames % 17 else 0)


def frame_start(token):
    """Pixel frame an H3 video token starts at: tokens hold 1, 4, 4, 4, 4 frames."""
    return token // 5 * 17 + (0 if token % 5 == 0 else 1 + (token % 5 - 1) * 4)


def add_clip(previous, frames, overlap_frames):
    """Token windows [start, end) after appending a clip; the first clip takes 17n + 5 frames."""
    if previous is None:
        if frames < 5 or (frames - 5) % 17:
            raise ValueError("The first clip needs 17n + 5 frames (22, 39 ... 124 ...), got {}".format(frames))
        return [(0, latent_tokens(frames))]
    if frames <= 0 or frames % 17:
        raise ValueError("A continuation adds a positive multiple of 17 new frames, got {}".format(frames))
    if overlap_frames < 5 or (overlap_frames - 5) % 17:
        raise ValueError("The hidden overlap needs 17n + 5 frames (5, 22, 39 ...), got {}".format(overlap_frames))
    end = previous[-1][1]
    overlap = latent_tokens(overlap_frames)
    if overlap >= end - previous[-1][0]:
        raise ValueError("A {}-frame overlap does not fit in the previous {}-frame clip".format(
            overlap_frames, frame_start(end) - frame_start(previous[-1][0])))
    return list(previous) + [(end - overlap, end + frames // 17 * 5)]


def region_of(window, total, count):
    """The conditioning core gives a window when splitting `count` combined conditionings by window centre."""
    first, last = window[0], window[1] - 1
    return min(max(int((first + last) / (2 * total) * count), 0), count - 1)


def check_windows(windows, latent_t):
    if windows[-1][1] != latent_t:
        raise ValueError("The clip windows cover {} video tokens ({} frames) but the draft has {} ({} frames)".format(
            windows[-1][1], frame_start(windows[-1][1]), latent_t, frame_start(latent_t)))
    for i, w in enumerate(windows):
        if region_of(w, latent_t, len(windows)) != i:
            raise ValueError("Clip {}'s window {}-{} would get conditioning {} when core splits them by window "
                             "centre; clips this uneven cannot each keep their own prompt".format(
                                 i + 1, w[0], w[1], region_of(w, latent_t, len(windows)) + 1))


def schedule(windows):
    import comfy.context_windows

    def func(num_frames, handler, model_options):
        check_windows(windows, num_frames)
        return [list(range(a, b)) for a, b in windows]
    return comfy.context_windows.ContextSchedule(SCHEDULE_NAME, func)


class H3RegenerateClipWindows:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "frames": ("INT", {"default": 124, "min": 5, "max": 16384,
                               "tooltip": "The first clip's total frames (17n + 5), or the new frames a continuation adds (a multiple of 17)."}),
            "overlap_frames": ("INT", {"default": 39, "min": 5, "max": 16384, "step": 17,
                                       "tooltip": "Continuations only: the hidden frames shared with the previous clip (17n + 5), as in the draft."}),
        }, "optional": {
            "previous": (CLIP_WINDOWS, {"tooltip": "The windows of the clips before this one. Leave empty for the first clip."}),
        }}

    RETURN_TYPES = (CLIP_WINDOWS,)
    RETURN_NAMES = ("clip_windows",)
    FUNCTION = "add"
    CATEGORY = "sampling/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = ("One window per drafted clip, for H3 Regenerate Plan: the first clip's frames, then each continuation "
                   "from its hidden overlap to its end. Combine the clips' conditionings in the same order.")

    def add(self, frames, overlap_frames, previous=None):
        return (add_clip(previous, frames, overlap_frames),)
