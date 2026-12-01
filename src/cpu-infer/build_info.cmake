set(revision "unknown")
if(GIT)
    execute_process(COMMAND "${GIT}" describe --always --dirty --long --abbrev=40
        WORKING_DIRECTORY "${ROOT}" OUTPUT_VARIABLE git_revision
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE git_result)
    if(git_result EQUAL 0)
        set(revision "${git_revision}")
    endif()
endif()
file(CONFIGURE OUTPUT "${OUT}" CONTENT [=[
#pragma once
inline constexpr auto build_revision = R"build(@revision@)build";
inline constexpr auto build_flags = R"build(@BUILD_FLAGS@ -std=c++20 -Wall -Wextra -Wpedantic)build";
inline constexpr auto build_config = R"build(@BUILD_CONFIG@)build";
inline constexpr auto build_version = "@PROJECT_VERSION@";
]=] @ONLY)
