House prices benchmark
======================
|Build Status| |Python 3.10+|

Which method predicts house prices with the smallest error? This benchmark
predicts the sale price of a home from its floor area, its location and its
number of bedrooms. Every method trains on the same homes and is tested on the
same held-out homes, and the main metric is the average price error (mean
absolute error) in the currency of the dataset.

Datasets:

- **Ames**: home sales in Ames, Iowa, described by floor area, location and
  number of bedrooms, with prices in US dollars.
- **California**: block groups from the 1990 California census, with the
  median home value of each block in US dollars.
- **Simulated**: synthetic homes, for quick tests without download.

It is a small, readable example of a `benchopt <https://benchopt.github.io>`_
benchmark: add your method as one file in ``solvers/`` and see how it compares.

Install
-------

.. code-block::

   $ pip install -U benchopt
   $ git clone https://github.com/benchopt/benchmark_house_prices
   $ benchopt run benchmark_house_prices

Options restrict the run to some methods or datasets, for example:

.. code-block::

   $ benchopt run benchmark_house_prices -s "Linear regression" -d Ames

Use ``benchopt run -h`` for more options, or visit https://benchopt.github.io.

.. |Build Status| image:: https://github.com/benchopt/benchmark_house_prices/workflows/Tests/badge.svg
   :target: https://github.com/benchopt/benchmark_house_prices/actions
.. |Python 3.10+| image:: https://img.shields.io/badge/python-3.10%2B-blue
   :target: https://www.python.org/downloads/release/python-3100/
