#Converts videos to mp3
import os
import subprocess

files = os.listdir("videos")

for file in files:
    left, right = file.split(". ", 1)
    lecture_number = left.split(" ")[1] 
    file_name = right.rsplit(".", 1)[0]
    print(lecture_number, file_name)
    subprocess.run(["ffmpeg", "-i", f"videos/{file}", f"audios/{lecture_number}_{file_name}.mp3"])

