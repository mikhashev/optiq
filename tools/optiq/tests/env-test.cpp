// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The three ways an OptiQ knob is read (optiq-env.h): a switch, a whole number in a range, a word of a list. What does not fit is not taken: the default is.
#include "../stage/util/optiq-env.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

static void check(bool ok, const std::string & what) { if (!ok) throw std::runtime_error("env check failed: " + what); }

static void set(const char * value) { if (value) setenv("OPTIQ_ENV_TEST", value, 1); else unsetenv("OPTIQ_ENV_TEST"); }

int main() {
    try {
        // a switch: unset and empty give the default, 0 / false / no / off and 1 / true / yes / on their value, anything else the default
        for (const bool fallback : { false, true }) {
            set(nullptr); check(optiq_env_bool("OPTIQ_ENV_TEST", fallback) == fallback, "unset gives the default");
            set("");      check(optiq_env_bool("OPTIQ_ENV_TEST", fallback) == fallback, "empty gives the default");
            for (const char * v : { "0", "false", "no", "off" }) { set(v); check(!optiq_env_bool("OPTIQ_ENV_TEST", fallback), std::string(v) + " is false"); }
            for (const char * v : { "1", "true", "yes", "on" }) { set(v); check(optiq_env_bool("OPTIQ_ENV_TEST", fallback), std::string(v) + " is true"); }
            for (const char * v : { "2", "maybe", "TRUE", "-1" }) { set(v); check(optiq_env_bool("OPTIQ_ENV_TEST", fallback) == fallback, std::string(v) + " gives the default"); }
        }
        // a flag is a switch that is off by default: =0 does not switch it on
        set("0"); check(!optiq_env_flag("OPTIQ_ENV_TEST"), "=0 does not switch a flag on");
        set("1"); check(optiq_env_flag("OPTIQ_ENV_TEST"), "=1 switches a flag on");
        set(nullptr); check(!optiq_env_flag("OPTIQ_ENV_TEST"), "an unset flag is off");

        // a whole number in [lo, hi]
        set(nullptr); check(optiq_env_int("OPTIQ_ENV_TEST", 7, 1, 10) == 7, "unset gives the default");
        set("");      check(optiq_env_int("OPTIQ_ENV_TEST", 7, 1, 10) == 7, "empty gives the default");
        set("3");     check(optiq_env_int("OPTIQ_ENV_TEST", 7, 1, 10) == 3, "3 is 3");
        set("1");     check(optiq_env_int("OPTIQ_ENV_TEST", 7, 1, 10) == 1, "the low end is taken");
        set("10");    check(optiq_env_int("OPTIQ_ENV_TEST", 7, 1, 10) == 10, "the high end is taken");
        set("-5");    check(optiq_env_int("OPTIQ_ENV_TEST", 0, -10, 10) == -5, "a negative number in range is taken");
        for (const char * v : { "0", "11", "-1", "abc", "3x", "x3", "3.5", "0x4", "9999999999999999999999" }) {
            set(v); check(optiq_env_int("OPTIQ_ENV_TEST", 7, 1, 10) == 7, std::string(v) + " gives the default");
        }

        // a word of a list: its index, -1 when unset or not on the list
        set(nullptr); check(optiq_env_choice("OPTIQ_ENV_TEST", {"always", "never"}) == -1, "unset gives -1");
        set("always"); check(optiq_env_choice("OPTIQ_ENV_TEST", {"always", "never"}) == 0, "the first word");
        set("never");  check(optiq_env_choice("OPTIQ_ENV_TEST", {"always", "never"}) == 1, "the second word");
        set("Never");  check(optiq_env_choice("OPTIQ_ENV_TEST", {"always", "never"}) == -1, "a word of another case is not on the list");
        set("yes");    check(optiq_env_choice("OPTIQ_ENV_TEST", {"always", "never"}) == -1, "a word that is not on the list gives -1");

        // saying that a knob has no effect does not change anything and does not fail
        set("5"); optiq_env_ignored("OPTIQ_ENV_TEST", "this test has nothing to apply it to"); optiq_env_ignored("OPTIQ_ENV_TEST", "this test has nothing to apply it to");
        set(nullptr); optiq_env_ignored("OPTIQ_ENV_TEST", "an unset knob says nothing");

        puts("env test passed");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
