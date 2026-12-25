import sys
from unittest.mock import MagicMock
m=MagicMock(); sys.modules['plotly']=m; sys.modules['plotly.graph_objects']=m.graph_objects
