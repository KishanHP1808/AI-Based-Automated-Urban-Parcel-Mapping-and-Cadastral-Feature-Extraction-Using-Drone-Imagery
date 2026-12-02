<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology" version="3.34">
  <renderer-v2 attr="boundary_state" type="categorizedSymbol" symbollevels="0">
    <categories>
      <category value="existing_cadastral" label="Existing Cadastral" symbol="0" render="true"/>
      <category value="ai_detected" label="AI Detected" symbol="1" render="true"/>
      <category value="inferred_occluded" label="Inferred Occluded (Warning)" symbol="2" render="true"/>
      <category value="auto_adjusted" label="Auto-Adjusted" symbol="3" render="true"/>
      <category value="manually_verified" label="Manually Verified" symbol="4" render="true"/>
    </categories>
    <symbols>
      <symbol name="0" type="line"><layer class="SimpleLine"><prop k="line_color" v="107,114,128,255"/><prop k="line_width" v="0.5"/></layer></symbol>
      <symbol name="1" type="line"><layer class="SimpleLine"><prop k="line_color" v="37,99,235,255"/><prop k="line_width" v="0.7"/></layer></symbol>
      <symbol name="2" type="line"><layer class="SimpleLine"><prop k="line_color" v="220,38,38,255"/><prop k="line_style" v="dash"/><prop k="line_width" v="0.9"/></layer></symbol>
      <symbol name="3" type="line"><layer class="SimpleLine"><prop k="line_color" v="249,115,22,255"/><prop k="line_width" v="0.7"/></layer></symbol>
      <symbol name="4" type="line"><layer class="SimpleLine"><prop k="line_color" v="22,163,74,255"/><prop k="line_width" v="0.9"/></layer></symbol>
    </symbols>
  </renderer-v2>
</qgis>
