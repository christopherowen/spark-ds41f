"""screen.py TALK [no-screen]: use the screen in every way while screen_hold.py holds the tables. Runs on the node, as root.

Every step is followed by a comparison of all words of the tables; the first changed word ends the test. At the end, and after
any error, the connector, the picture, the console and the cursor are as they were. "no-screen": only the steps that need none.
"""

import ctypes
import fcntl
import glob
import hashlib
import json
import mmap
import os
import struct
import subprocess
import sys
import time

TALK, NO_SCREEN = sys.argv[1], "no-screen" in sys.argv[2:]
MODE = struct.Struct("<I10H3I32s")
GET_RES, SET_CRTC, GET_ENCODER = 0xC04064A0, 0xC06864A2, 0xC01464A6
GET_CONNECTOR, ADD_FB, RM_FB = 0xC05064A7, 0xC01C64AE, 0xC00464AF
CREATE_DUMB, MAP_DUMB, DESTROY_DUMB = 0xC02064B2, 0xC01064B3, 0xC00464B4
number = 0


class Changed(Exception):
    pass


def ask(what):
    global number
    path = f"{TALK}/answer.{number}"
    with open(f"{TALK}/ask.{number}.part", "w") as f:
        f.write(what)
    os.rename(f"{TALK}/ask.{number}.part", f"{TALK}/ask.{number}")
    end = time.time() + 60
    while not os.path.exists(path):
        if time.time() > end:
            raise RuntimeError(f"no answer to {what}")
        time.sleep(0.02)
    number += 1
    return json.load(open(path))


def check(step):
    found = ask("check")
    changed = {name: t for name, t in found.items() if t["changed"]}
    words = sum(t["words"] for t in found.values())
    result = "CHANGED " + json.dumps(changed) if changed else f"all {words:,} words unchanged"
    print(f"[{time.strftime('%T', time.gmtime())}] {step}: {result}", flush=True)
    if changed or not words:
        raise Changed(step)


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def read(path):
    return open(path).read().strip()


def call(fd, request, layout, *values):
    data = bytearray(struct.pack(layout, *values))
    fcntl.ioctl(fd, request, data, True)
    return struct.unpack(layout, data)


class Card:
    def __init__(self):
        self.fd = os.open("/dev/dri/card0", os.O_RDWR | os.O_CLOEXEC)
        self.pictures = []

    def ids(self):
        counts = call(self.fd, GET_RES, "<4Q8I", *[0] * 12)[4:8]
        arrays = [(ctypes.c_uint32 * max(n, 1))() for n in counts]
        call(self.fd, GET_RES, "<4Q8I", 0, *[ctypes.addressof(a) for a in arrays[1:]], 0, *counts[1:], 0, 0, 0, 0)
        return [list(a)[:n] for a, n in zip(arrays, counts)]

    def connected(self):
        """(connector, crtc, modes) of the connected screen."""
        _, crtcs, connectors, _ = self.ids()
        for connector in connectors:
            first = call(self.fd, GET_CONNECTOR, "<4Q12I", 0, 0, 0, 0, 0, 0, 0, 0, connector, *[0] * 7)
            count, encoder, connection = first[4], first[7], first[11]
            if connection != 1 or not count:
                continue
            modes = (ctypes.c_char * (MODE.size * count))()
            got = call(self.fd, GET_CONNECTOR, "<4Q12I", 0, ctypes.addressof(modes), 0, 0, count, 0, 0, 0, connector, *[0] * 7)
            crtc = call(self.fd, GET_ENCODER, "<5I", encoder, 0, 0, 0, 0)[2] if encoder else 0
            data = bytes(modes)[: MODE.size * min(count, got[4])]
            return connector, crtc or crtcs[0], [MODE.unpack_from(data, i) for i in range(0, len(data), MODE.size)]
        return None

    def picture(self, width, height, seed):
        """A buffer of the display driver with a known pattern: (id, view, the pattern's hash, bytes)."""
        got = call(self.fd, CREATE_DUMB, "<6IQ", height, width, 32, 0, 0, 0, 0)
        handle, pitch, size = got[4], got[5], got[6]
        try:
            fb = call(self.fd, ADD_FB, "<7I", 0, width, height, pitch, 32, 24, handle)[0]
            offset = call(self.fd, MAP_DUMB, "<2IQ", handle, 0, 0)[2]
            view = mmap.mmap(self.fd, size, offset=offset)
        except OSError:
            call(self.fd, DESTROY_DUMB, "<I", handle)
            raise
        row = b"".join(struct.pack("<I", (x * 2654435761 + seed * 977) & 0xFFFFFF) for x in range(pitch // 4))
        whole = (row * (size // pitch + 1))[:size]
        view[:] = whole
        self.pictures.append((fb, handle, view))
        return fb, view, hashlib.sha256(whole).hexdigest(), size

    def show(self, screen, mode, fb):
        connector, crtc, _ = screen
        ids = (ctypes.c_uint32 * 1)(connector)
        call(self.fd, SET_CRTC, "<Q7I68s", ctypes.addressof(ids), 1, crtc, fb, 0, 0, 0, 1, MODE.pack(*mode))

    def close(self):
        for fb, handle, view in self.pictures:
            view.close()
            call(self.fd, RM_FB, "<I", fb)
            call(self.fd, DESTROY_DUMB, "<I", handle)
        self.pictures = []
        os.close(self.fd)  # the kernel puts its console back


def console():
    """What /dev/fb0 shows, as a hash."""
    return hashlib.sha256(open("/dev/fb0", "rb").read()).hexdigest()


def available():
    return int(next(line for line in open("/proc/meminfo") if line.startswith("MemAvailable")).split()[1]) >> 10


def many_pictures(card, screen):
    """Pictures of 3840x2160 until the driver has no more room: what does it do then?"""
    for count in range(1, 9):
        before = available()
        try:
            fb, view, want, size = card.picture(3840, 2160, count)
        except OSError as error:
            print(f"   picture {count} of 3840x2160: refused by the driver ({error}); {available() - before:+d} MiB of ordinary memory")
            check(f"after the refused picture {count}")
            return
        shown = "not shown"
        if screen:
            try:
                card.show(screen, screen[2][0], fb)
                shown = "on the screen"
            except OSError as error:
                shown = f"the driver refuses to show it ({error})"
        same = hashlib.sha256(view[:]).hexdigest() == want
        print(f"   picture {count} of 3840x2160: {size >> 20} MiB, {shown}, its content {'as written' if same else 'CHANGED'}; "
              f"{available() - before:+d} MiB of ordinary memory", flush=True)
        check(f"after picture {count}")
    print("   eight pictures and no refusal")


def screen_state(connector):
    return {"terminal": read("/sys/class/tty/tty0/active"), "size": read("/sys/class/graphics/fb0/virtual_size"),
            "status": read(f"{connector}/status"), "enabled": read(f"{connector}/enabled"), "modes": read(f"{connector}/modes").split()}


def main():
    card, state = None, {}
    paths = [p for p in glob.glob("/sys/class/drm/card0-*/status") if read(p) == "connected"]
    connector = os.path.dirname(paths[0]) if paths else None
    if not NO_SCREEN:
        assert connector and os.path.exists("/dev/fb0"), "no connected screen"
        state = screen_state(connector)
        print("before:", json.dumps({"connector": os.path.basename(connector), **state}))
    try:
        if NO_SCREEN:
            print("free before:", ask("free")["free"])
            print("tables:", json.dumps(ask("take")))
            print("free with the tables:", ask("free")["free"])
            check("tables written")
            card = Card()
            many_pictures(card, None)
            print("free with the pictures:", ask("free")["free"])
            return
        tty, terminal = f"/dev/{state['terminal']}", state["terminal"].removeprefix("tty")
        write(tty, "\033[?25l")  # no cursor, so that two pictures of the console can be compared
        time.sleep(0.5)
        text = console()
        print("free, the console on the screen:", ask("free")["free"])
        # A picture that is there first must survive our tables.
        card = Card()
        screen = card.connected()
        modes = sorted(screen[2], key=lambda m: m[1] * m[6])
        fb, view, want, size = card.picture(modes[0][1], modes[0][6], 0)
        card.show(screen, modes[0], fb)
        print(f"free, with one more picture of {modes[0][1]}x{modes[0][6]} ({size >> 20} MiB):", ask("free")["free"])
        print("tables:", json.dumps(ask("take")))
        print("free with the tables:", ask("free")["free"])
        check("tables written")
        print("   the picture on the screen:", "unchanged" if hashlib.sha256(view[:]).hexdigest() == want else "CHANGED")
        card.close()
        card = None
        time.sleep(0.5)
        print("   the console:", "unchanged" if console() == text else "CHANGED")
        # Text and pixels.
        write(tty, "\r\n".join(f"line {i} " + "x" * 60 for i in range(200)))
        check("200 lines of text")
        size = int(read("/sys/class/graphics/fb0/stride")) * int(state["size"].split(",")[1])
        for value in (b"\xff", b"\x00", b"\x5a"):
            with open("/dev/fb0", "r+b", buffering=0) as f:
                f.write(value * size)
            check(f"/dev/fb0 filled with {value.hex()}")
        # Another terminal and back; dark and on again.
        subprocess.run(["chvt", "12"], check=True)
        check("terminal 12")
        subprocess.run(["chvt", terminal], check=True)
        check("back to the first terminal")
        write("/sys/class/graphics/fb0/blank", "4")
        check("screen dark")
        write("/sys/class/graphics/fb0/blank", "0")
        check("screen on")
        # Every resolution the screen offers, the largest last.
        card = Card()
        screen = card.connected()
        for mode in modes:
            fb, view, want, size = card.picture(mode[1], mode[6], 7)
            card.show(screen, mode, fb)
            time.sleep(0.3)
            check(f"{mode[1]}x{mode[6]} at {mode[11]} Hz, {size >> 20} MiB")
            print("   the picture:", "unchanged" if hashlib.sha256(view[:]).hexdigest() == want else "CHANGED")
        card.close()
        card = None
        check("console back")
        # The cable, in software.
        for turn in (1, 2):
            write(f"{connector}/status", "off")
            time.sleep(0.5)
            check(f"connector off ({read(connector + '/status')})")
            write(f"{connector}/status", "detect")
            time.sleep(1)
            check(f"connector on ({read(connector + '/status')}, {read(connector + '/enabled')})")
        # Pictures that need more than is left.
        card = Card()
        many_pictures(card, card.connected())
        print("free with the pictures:", ask("free")["free"])
        card.close()
        card = None
        time.sleep(0.5)
        check("pictures given back")
    except Changed as step:
        print(f"STOPPED: the tables changed at: {step}")
    finally:
        if card:
            card.close()
        if state:
            write(f"{connector}/status", "detect")
            time.sleep(0.5)
            write("/sys/class/graphics/fb0/blank", "0")
            subprocess.run(["chvt", "12"])
            subprocess.run(["chvt", state["terminal"].removeprefix("tty")])
            subprocess.run(["deallocvt", "12"])
            write(f"/dev/{state['terminal']}", "\033[?25h\033c")
            now = screen_state(connector)
            print("after:", json.dumps(now), "as before" if now == state else "NOT AS BEFORE")
        ask("drop")
        print("free at the end:", ask("free")["free"])
        ask("end")


main()
