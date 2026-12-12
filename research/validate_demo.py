from streamlit.testing.v1 import AppTest

app = AppTest.from_file("inspection/ui/app.py", default_timeout=90).run()
assert not app.exception, app.exception
app.button[0].click().run()
assert not app.exception, app.exception
assert {m.label for m in app.metric} >= {"Baseline", "Patchcore"}
print("Streamlit rendered and ran live inference through its inspection button")
