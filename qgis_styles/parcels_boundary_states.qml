<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology|Labeling" version="3.34">
  <renderer-v2 attr="boundary_state" type="categorizedSymbol" symbollevels="0" enableorderby="0">
    <categories>
      <category value="existing_cadastral" label="Existing Cadastral (Legacy)" symbol="0" render="true"/>
      <category value="ai_detected" label="AI Detected (Visible Features)" symbol="1" render="true"/>
      <category value="inferred_occluded" label="Inferred Occluded (Uncertain Draft)" symbol="2" render="true"/>
      <category value="auto_adjusted" label="Auto-Adjusted (ICP + LSA)" symbol="3" render="true"/>
      <category value="manually_verified" label="Manually Verified (HITL)" symbol="4" render="true"/>
    </categories>
    <symbols>
      <symbol name="0" type="fill" alpha="0.35"><layer class="SimpleFill"><prop k="color" v="120,120,120,80"/><prop k="outline_color" v="90,90,90,255"/><prop k="outline_width" v="0.5"/></layer></symbol>
      <symbol name="1" type="fill" alpha="0.45"><layer class="SimpleFill"><prop k="color" v="37,99,235,60"/><prop k="outline_color" v="37,99,235,255"/><prop k="outline_width" v="0.6"/></layer></symbol>
      <symbol name="2" type="fill" alpha="0.35"><layer class="SimpleFill"><prop k="color" v="220,38,38,40"/><prop k="outline_color" v="220,38,38,255"/><prop k="outline_style" v="dash"/><prop k="outline_width" v="0.7"/></layer></symbol>
      <symbol name="3" type="fill" alpha="0.40"><layer class="SimpleFill"><prop k="color" v="234,88,12,50"/><prop k="outline_color" v="234,88,12,255"/><prop k="outline_width" v="0.6"/></layer></symbol>
      <symbol name="4" type="fill" alpha="0.45"><layer class="SimpleFill"><prop k="color" v="22,163,74,60"/><prop k="outline_color" v="22,163,74,255"/><prop k="outline_width" v="0.8"/></layer></symbol>
    </symbols>
  </renderer-v2>
</qgis>
