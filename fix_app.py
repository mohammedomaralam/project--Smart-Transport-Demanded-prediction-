from pathlib import Path

path = Path(__file__).parent / "app.py"
code = path.read_text(encoding="utf-8")
marker = "ADMIN_EMAIL = os.environ.get("

if "\ninit_db()" in code:
    print("app.py is already fixed.")
elif marker not in code:
    print("Could not find the right place. app.py was not changed.")
else:
    fixed = code.replace(marker, "init_db()  # create tables on Render too\n\n\n" + marker, 1)
    path.write_text(fixed, encoding="utf-8")
    print("Fixed: init_db() added to app.py")