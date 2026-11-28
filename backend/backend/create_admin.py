from main import SessionLocal, Admin, password_hash
from sqlalchemy import select, func
from getpass import getpass

email = "moh@gmail.com"
password = getpass("Enter new admin password: ")

with SessionLocal() as db:
    admin = db.scalar(
        select(Admin).where(func.lower(Admin.email) == email.lower())
    )

    if admin is None:
        admin = Admin(
            name="System Administrator",
            email=email,
            password_hash=password_hash.hash(password),
            role="admin",
            is_active=True
        )
        db.add(admin)
        print("Admin account created successfully.")
    else:
        admin.password_hash = password_hash.hash(password)
        admin.is_active = True
        print("Admin password updated successfully.")

    db.commit()