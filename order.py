"""Execution order: let refinement start only after the draft video is saved."""


class H3WaitForSavedVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "The draft latent, passed on unchanged."}),
        }, "optional": {
            "saved": ("VIDEO", {"tooltip": "A saver's 'saved' output, e.g. the draft video. Leave it empty, or mute "
                                           "the saver, to pass the latent on right away."}),
        }}

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    OUTPUT_TOOLTIPS = ("The same latent, available only once the video is saved.",)
    FUNCTION = "wait"
    CATEGORY = "latent/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = ("Passes the latent on only after the connected video is saved. Put it between the draft and the "
                   "refinement, so a failed refine still leaves the draft video on disk.")

    def wait(self, samples, saved=None):
        return (samples,)
