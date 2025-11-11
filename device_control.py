class DeviceController:
    def __init__(self):
        pass

    # Lights
    def light_on(self): print(">> [HW] LIGHT_ON (hook device control here)")
    def light_off(self): print(">> [HW] LIGHT_OFF (hook device control here)")

    # Ambient
    def set_ambient_color(self, color): print(f">> [HW] AMBIENT_SET_COLOR color={color}")
    def ambient_warmer(self): print(">> [HW] AMBIENT_WARMER")
    def ambient_cooler(self): print(">> [HW] AMBIENT_COOLER")

    # Audio
    def volume_up(self): print(">> [HW] VOLUME_UP")
    def volume_down(self): print(">> [HW] VOLUME_DOWN")
    def mute(self): print(">> [HW] MUTE")
    def next_track(self): print(">> [HW] TRACK_NEXT")
    def prev_track(self): print(">> [HW] TRACK_PREV")
    def play(self): print(">> [HW] PLAY")
    def pause(self): print(">> [HW] PAUSE")

    # AC / Climate
    def ac_on(self): print(">> [HW] AC_ON")
    def ac_off(self): print(">> [HW] AC_OFF")
    def temp_up(self): print(">> [HW] TEMP_UP")
    def temp_down(self): print(">> [HW] TEMP_DOWN")
    def temp_set(self, degrees_c): print(f">> [HW] TEMP_SET {degrees_c}C")
    def defog_front(self): print(">> [HW] DEFOG_FRONT")

    # Seats
    def seat_heater_on(self, side="driver"): print(f">> [HW] SEAT_HEATER_ON side={side}")
    def seat_heater_off(self, side="driver"): print(f">> [HW] SEAT_HEATER_OFF side={side}")
    def seat_level_up(self, side="driver"): print(f">> [HW] SEAT_LEVEL_UP side={side}")
    def seat_level_down(self, side="driver"): print(f">> [HW] SEAT_LEVEL_DOWN side={side}")

    # Windows / Doors
    def window_open(self, side="driver"): print(f">> [HW] WINDOW_OPEN side={side}")
    def window_close(self, side="driver"): print(f">> [HW] WINDOW_CLOSE side={side}")
    def door_lock(self): print(">> [HW] DOOR_LOCK")
    def door_unlock(self): print(">> [HW] DOOR_UNLOCK")

    # Navigation
    def nav_home(self): print(">> [HW] NAV_HOME")
    def nav_work(self): print(">> [HW] NAV_WORK")
    def nav_poi(self, poi): print(f">> [HW] NAV_POI {poi}")
    def nav_cancel(self): print(">> [HW] NAV_CANCEL")
