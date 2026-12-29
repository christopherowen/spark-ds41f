cd ~/know-the-next-step
SLOTS=5640 WINDOW=2 HELD=0 WORKERS=5 bash go.sh w-idle04 idle04 1 1 pause-1.txt
ORDER=1 SLOTS=5640 WINDOW=2 HELD=0 WORKERS=5 bash go.sh w-idle04 idle04 1 1 pause-1-shuffled.txt
SLOTS=10240 WINDOW=2 HELD=0 WORKERS=5 bash go.sh w-idle04 idle04 1 1 pause-10240.txt
ORDER=1 SLOTS=10240 WINDOW=2 HELD=0 WORKERS=5 bash go.sh w-idle04 idle04 1 1 pause-10240-shuffled.txt
