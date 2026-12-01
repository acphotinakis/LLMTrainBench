import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def stage_app():
    from ui.stage_page import render_stage_page

    render_stage_page("pretrain")


class StagePageTests(unittest.TestCase):
    def test_gpu_counts_and_smoke_mode(self):
        for count in (0, 1, 4):
            with self.subTest(cuda_gpus=count), patch(
                "ui.theme.gpu_status", return_value=[(i, "GPU", 0, 1, 0) for i in range(count)]
            ), patch("ui.stage_page.render_form") as form, patch(
                "ui.stage_page.render_doc"
            ), patch("ui.jobs.status", return_value="none"), patch(
                "ui.jobs.gpu_busy", return_value=None
            ), patch("ui.jobs.tail_log", return_value=""), patch(
                "ui.metrics.latest_log", return_value=None
            ):
                app = AppTest.from_function(stage_app).run()
                self.assertFalse(app.exception)
                self.assertEqual(form.call_args.kwargs["nproc"], 2 if count > 1 else 1)
                self.assertEqual(len(app.slider), 1 if count > 1 else 0)
                if count > 1:
                    app.slider[0].set_value(4).run()
                    self.assertEqual(form.call_args.kwargs["nproc"], 4)
                app.toggle(key="smoke_pretrain").set_value(True).run()
                self.assertFalse(app.exception)
                self.assertEqual(form.call_args.kwargs["nproc"], 1)
                self.assertEqual(len(app.slider), 0)


if __name__ == "__main__":
    unittest.main()
