project(
    'coordinationz',
    'c',
    version: '0.3.0',
    license: 'MIT',
    default_options: ['c_std=c11', 'optimization=3', 'warning_level=3'],
)

host_system = host_machine.system()
if host_system == 'darwin'
    add_project_arguments('-DOSX', '-DCV_USE_LIBDISPATCH=1', '-fblocks', language: 'c')
elif host_system == 'windows'
    add_project_arguments('-DWIN32', '-D__WIN32__', language: 'c')
else
    add_project_arguments('-DLinux', '-D_GNU_SOURCE=1', '-DCV_USE_OPENMP=1', language: 'c')
endif

subdir('source')
