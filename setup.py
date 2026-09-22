from setuptools import setup
import os


# Create list of data files
def find_data_files(directory):

    paths = []

    for (path, directories, filenames) in os.walk(directory):

        for filename in filenames:

            paths.append(os.path.join("..", path, filename))

    return paths


extra_files = find_data_files("popsynth/data")

# Static version (was versioneer, which needs pkg_resources / git-tag
# introspection that breaks editable installs under uv on Python 3.12).
setup(
    version="1.1.1+py312",
    include_package_data=True,
    package_data={"": extra_files},
)
