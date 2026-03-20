import glob
import shutil
import uuid

for i in glob.glob("data_2/targets/**/ZONE.json", recursive=True):
    shutil.copyfile(i, f"data_2/targets/organized/{uuid.uuid4().hex}.json")
