"""Run an opt-in, isolated CPU UI smoke test using the licensed local dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys

from streamlit.testing.v1 import AppTest


def app_for(root):
    os.environ["GROUP16_DATASET"] = str(root)
    app = AppTest.from_file("inspection/ui/app.py", default_timeout=360).run()
    assert not app.exception, app.exception
    return app


def main(root):
    runtime = Path(".runtime").resolve()
    runtime.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="Group 16 smoke ", dir=runtime) as path:
        smoke = Path(path)
        os.environ["GROUP16_PREPARED"] = str(smoke/"cache")
        os.environ["GROUP16_DEVICE"] = "cpu"
        app = app_for(smoke/"missing")
        assert app.error and not app.selectbox
        data = smoke/"Dataset"
        (data/"unrelated"/"train"/"good").mkdir(parents=True)
        assert app_for(data).error
        (data/"bottle").symlink_to(root/"bottle",target_is_directory=True)
        app = app_for(data)
        assert app.sidebar.selectbox[0].options == ["Bottle"]
        assert not app.error
        app.button[0].click().run()
        assert not app.exception and not app.error
        assert {"Baseline","Patchcore"} <= {metric.label for metric in app.metric}
        print("Single original category and CPU live inspection passed.",flush=True)
        nested = data/"mvtec_anomaly_detection"
        nested.mkdir()
        for category in ("metal_nut","leather","toothbrush"):
            (nested/category).symlink_to(root/category,target_is_directory=True)
        app = app_for(data)
        assert set(app.sidebar.selectbox[0].options) == {"Bottle","Leather","Metal Nut","Toothbrush"}
        for category in ("leather","metal_nut"):
            app.sidebar.selectbox[0].set_value(category).run()
            assert not app.exception and not app.error
            assert any("Original academic benchmark" in item.value for item in app.caption)
        app.sidebar.selectbox[0].set_value("toothbrush").run()
        assert not app.exception
        assert app.button[0].label == "Prepare category"
        app.button[0].click().run()
        assert not app.exception and not app.error, (app.exception,app.error)
        assert {"Projected gross PatchCore savings","Signal batches"} <= {item.label for item in app.metric}
        outcomes = list((smoke/"cache").glob("*/toothbrush/policies.csv"))
        assert len(outcomes) == 1
        timestamp = outcomes[0].stat().st_mtime_ns
        app.run()
        assert not app.exception and outcomes[0].stat().st_mtime_ns == timestamp
        assert all(button.label != "Prepare category" for button in app.button)
        app.button[0].click().run()
        assert not app.exception and not app.error
        assert {"Baseline","Patchcore"} <= {metric.label for metric in app.metric}
        print("Nested multi-category discovery, all original artifacts, Toothbrush preparation, "
              "economics, SPC, CPU inference and cache reuse passed.",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
