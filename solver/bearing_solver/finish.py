from .mesh import diagnostic


def finish(a, x):
    a.solution = x
    a.integrate()
    a.result.update(diagnostic(a))
    return a
